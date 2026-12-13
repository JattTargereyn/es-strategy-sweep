"""0DTE SPX options strategy backtest from Databento cbbo-1m quotes.

  python3 odte_run.py /Users/you/ES_MBO/spx_options

Reads every cbbo-1m file under the folder (other schemas are skipped), keeps options that expire the same
day (0DTE, SPXW preferred), and for each day:
  - SPX level each minute from put-call parity on the most at-the-money strikes (no separate index feed needed)
  - implied vol and delta for every option at each entry time (Black-Scholes, trading-time clock)
  - trades each strategy with REAL quotes: sell at the bid, buy at the ask; $1.00/contract fees per side
  - optional stop: when the position's mid value reaches k x the credit received, close at bid/ask
  - otherwise held to expiry and cash-settled at the parity SPX level at the close

Strategies (one trade per day per configuration, 1 lot):
  iron_condor    sell put & call at target delta, buy wings `width` points further out
  put_spread     the put side only        call_spread   the call side only
  iron_fly       sell the ATM straddle, buy wings `width` points out
  long_straddle  buy the ATM straddle; hold to the close or sell at 15:50

Judged by walk-forward (re-pick parameters monthly using only earlier days) with a block-bootstrap p-value
and Bonferroni correction, plus tail-risk stats: short premium can look great until one bad day.
"""
from __future__ import annotations

import argparse
import itertools
import os
import re
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
TZ = "America/New_York"
OSI = re.compile(r"^(?P<root>[A-Z]+)\s*(?P<ymd>\d{6})(?P<cp>[CP])(?P<k>\d{8})$")
FEE = 1.00          # $ per contract per transaction (commission + exchange fees, roughly)
MULT = 100.0
M_OPEN, M_CLOSE = 570, 960   # 09:30, 16:00 in minutes after midnight ET

# ----------------------------------------------------------------------------- math

def ncdf(x):
    # Abramowitz-Stegun 7.1.26 erf approximation (|err| < 1.5e-7), vectorised, no scipy needed
    z = np.abs(x) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * z)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-z * z)
    return 0.5 * (1.0 + np.sign(x) * y)


def bs_price(S, K, T, vol, is_call):
    sq = vol * np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * sq * sq) / sq
    d2 = d1 - sq
    c = S * ncdf(d1) - K * ncdf(d2)
    return np.where(is_call, c, c - S + K)


def implied_delta(S, K, T, mid, is_call):
    """Bisection IV on [0.01, 5] then BS delta; options with no time value get delta 0 / +-1."""
    lo, hi = np.full(K.shape, 0.01), np.full(K.shape, 5.0)
    for _ in range(60):
        m = 0.5 * (lo + hi)
        p = bs_price(S, K, T, m, is_call)
        hi = np.where(p > mid, m, hi)
        lo = np.where(p > mid, lo, m)
    iv = 0.5 * (lo + hi)
    sq = iv * np.sqrt(T)
    d1 = (np.log(S / K) + 0.5 * sq * sq) / sq
    delta = np.where(is_call, ncdf(d1), ncdf(d1) - 1.0)
    intrinsic = np.where(is_call, np.maximum(S - K, 0), np.maximum(K - S, 0))
    no_tv = ~np.isfinite(mid) | (mid - intrinsic <= 0.0)
    otm = np.where(is_call, K > S, K < S)
    delta = np.where(no_tv, np.where(otm, 0.0, np.where(is_call, 1.0, -1.0)), delta)
    return delta, iv

# ----------------------------------------------------------------------------- data

def find_cbbo(root):
    import databento as db
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.endswith((".dbn", ".dbn.zst")):
                p = os.path.join(dp, fn)
                try:
                    st = db.DBNStore.from_file(p)
                    sch = str(st.schema.value if hasattr(st.schema, "value") else st.schema).lower()
                except Exception:  # noqa: BLE001
                    continue
                if sch in ("cbbo-1m", "cbbo_1m", "bbo-1m", "bbo_1m"):
                    out.append(p)
    return sorted(out)


def load_quotes(paths):
    import databento as db
    frames = []
    for p in paths:
        df = db.DBNStore.from_file(p).to_df(map_symbols=True, price_type="float")
        if df.empty:
            continue
        ts = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.DatetimeIndex(df["ts_recv"])
        frames.append(pd.DataFrame({"ts": ts.tz_convert(TZ), "symbol": df["symbol"].astype(str).values,
                                    "bid": df["bid_px_00"].values, "ask": df["ask_px_00"].values}))
    q = pd.concat(frames, ignore_index=True)
    parts = q["symbol"].str.extract(OSI)
    q = q.join(parts).dropna(subset=["ymd"])
    q["expiry"] = pd.to_datetime(q["ymd"], format="%y%m%d").dt.date
    q["strike"] = q["k"].astype(np.int64) / 1000.0
    q["is_call"] = q["cp"] == "C"
    q["day"] = q["ts"].dt.date
    q = q[q["expiry"] == q["day"]]                     # 0DTE only
    if (q["root"] == "SPXW").any():
        q = q[q["root"] == "SPXW"]
    q["m"] = q["ts"].dt.hour * 60 + q["ts"].dt.minute
    return q[(q["m"] >= M_OPEN) & (q["m"] < M_CLOSE)]


class Day:
    """Quote panel for one day: rows = minutes 09:30..15:59, columns = options."""

    def __init__(self, q: pd.DataFrame):
        self.date = q["day"].iloc[0]
        inst = q.drop_duplicates("symbol").set_index("symbol")[["strike", "is_call"]].sort_values(["is_call", "strike"])
        self.syms = inst.index.to_numpy()
        self.K = inst["strike"].to_numpy(float)
        self.call = inst["is_call"].to_numpy(bool)
        rows = np.arange(M_OPEN, M_CLOSE)
        last_raw = q["m"].max()
        b = q.pivot_table(index="m", columns="symbol", values="bid", aggfunc="last").reindex(index=rows, columns=self.syms)
        a = q.pivot_table(index="m", columns="symbol", values="ask", aggfunc="last").reindex(index=rows, columns=self.syms)
        b, a = b.ffill().to_numpy(float, copy=True), a.ffill().to_numpy(float, copy=True)
        bad = ~np.isfinite(a) | (a <= 0) | (np.isfinite(b) & (b > a))
        a[bad] = np.nan
        b = np.where(bad, np.nan, np.where(np.isfinite(b), b, 0.0))
        self.bid, self.ask = b, a
        self.mid = 0.5 * (b + a)
        self.close_m = int(last_raw) + 1                # half-days close early
        self.spot = self._parity_spot()
        valid = np.flatnonzero(np.isfinite(self.spot[: self.close_m - M_OPEN]))
        self.settle = self.spot[valid[-1]] if len(valid) else np.nan

    def _parity_spot(self):
        ks = np.intersect1d(self.K[self.call], self.K[~self.call])
        if len(ks) == 0:
            return np.full(self.mid.shape[0], np.nan)
        ci = {k: i for i, k in zip(np.flatnonzero(self.call), self.K[self.call])}
        pi = {k: i for i, k in zip(np.flatnonzero(~self.call), self.K[~self.call])}
        C = self.mid[:, [ci[k] for k in ks]]
        P = self.mid[:, [pi[k] for k in ks]]
        est = ks[None, :] + C - P
        gap = np.where(np.isfinite(C) & np.isfinite(P), np.abs(C - P), np.inf)
        n = min(3, len(ks))
        idx = np.argsort(gap, axis=1)[:, :n]
        vals = np.take_along_axis(est, idx, axis=1)
        vals[np.take_along_axis(gap, idx, axis=1) == np.inf] = np.nan
        return np.nanmedian(vals, axis=1)

# ----------------------------------------------------------------------------- strategy engine

def entry_state(day: Day, m: int):
    r = m - M_OPEN
    S = day.spot[r]
    if not np.isfinite(S) or m >= day.close_m - 5:
        return None
    T = (day.close_m - m) / 390.0 / 252.0
    delta, iv = implied_delta(S, day.K, T, day.mid[r], day.call)
    return dict(r=r, S=S, delta=delta)


def pick(day, st, is_call, target=None, strike=None):
    ok = (day.call == is_call) & np.isfinite(day.ask[st["r"]])
    if strike is not None:
        cand = np.flatnonzero(ok)
        if not len(cand):
            return None
        j = cand[np.argmin(np.abs(day.K[cand] - strike))]
        return j if abs(day.K[j] - strike) <= 2.5 else None
    otm = ok & (day.K > st["S"] if is_call else day.K < st["S"]) & (day.bid[st["r"]] > 0)
    cand = np.flatnonzero(otm)
    if not len(cand):
        return None
    j = cand[np.argmin(np.abs(np.abs(st["delta"][cand]) - target))]
    # if the file lacks strikes that far out, don't silently trade a different delta
    return j if abs(abs(st["delta"][j]) - target) <= max(0.03, 0.5 * target) else None


def legs_for(day, st, struct, delta=None, width=None):
    S = st["S"]
    if struct in ("iron_condor", "put_spread", "call_spread"):
        legs = []
        for is_call in ([True, False] if struct == "iron_condor" else [struct == "call_spread"]):
            s = pick(day, st, is_call, target=delta)
            if s is None:
                return None
            w = pick(day, st, is_call, strike=day.K[s] + (width if is_call else -width))
            if w is None or w == s:
                return None
            legs += [(s, -1), (w, +1)]
        return legs
    atm_k = day.K[np.argmin(np.abs(day.K - S))]
    c, p = pick(day, st, True, strike=atm_k), pick(day, st, False, strike=atm_k)
    if c is None or p is None:
        return None
    if struct == "long_straddle":
        return [(c, +1), (p, +1)]
    wc, wp = pick(day, st, True, strike=atm_k + width), pick(day, st, False, strike=atm_k - width)
    if wc is None or wp is None:
        return None
    return [(c, -1), (p, -1), (wc, +1), (wp, +1)]


def run_trade(day, st, legs, stop=None, exit_m=None):
    """$ P&L of one lot. Shorts sold at bid / bought back at ask; longs the reverse."""
    r0 = st["r"]
    idx = np.array([j for j, _ in legs]); q = np.array([s for _, s in legs], float)
    b0, a0 = day.bid[r0, idx], day.ask[r0, idx]
    if np.any(~np.isfinite(a0)):
        return np.nan
    cash_in = np.sum(np.where(q < 0, b0, -a0))                    # credit (>0) or debit (<0)
    fees = FEE * len(legs)
    mid_credit = -np.sum(q * day.mid[r0, idx])
    end = day.close_m - M_OPEN
    if stop is not None and mid_credit > 0:
        val = -(day.mid[r0 + 1:end][:, idx] @ q)                   # mid cost to close
        hit = np.flatnonzero(val >= stop * mid_credit)
        if len(hit):
            r = r0 + 1 + hit[0]
            close_cost = np.sum(np.where(q < 0, day.ask[r, idx], -day.bid[r, idx]))
            if np.isfinite(close_cost):
                return (cash_in - close_cost) * MULT - 2 * fees
    if exit_m is not None and exit_m < day.close_m:
        r = exit_m - M_OPEN
        close_cost = np.sum(np.where(q < 0, day.ask[r, idx], -day.bid[r, idx]))
        if np.isfinite(close_cost):
            return (cash_in - close_cost) * MULT - 2 * fees
    S = day.settle
    intr = np.where(day.call[idx], np.maximum(S - day.K[idx], 0), np.maximum(day.K[idx] - S, 0))
    return (cash_in + np.sum(q * intr)) * MULT - fees               # cash settled: no closing fee


ENTRIES = [585, 630, 690, 750, 810, 870, 900]   # 09:45 10:30 11:30 12:30 13:30 14:30 15:00
GRID = {
    "iron_condor": dict(entry=ENTRIES, delta=[0.05, 0.10, 0.15, 0.20, 0.30], width=[5, 10, 20], stop=[None, 2.0, 3.0]),
    "put_spread": dict(entry=ENTRIES, delta=[0.05, 0.10, 0.15, 0.20, 0.30], width=[5, 10, 20], stop=[None, 2.0, 3.0]),
    "call_spread": dict(entry=ENTRIES, delta=[0.05, 0.10, 0.15, 0.20, 0.30], width=[5, 10, 20], stop=[None, 2.0, 3.0]),
    "iron_fly": dict(entry=ENTRIES, width=[10, 20, 40], stop=[None, 1.25, 1.5]),
    "long_straddle": dict(entry=ENTRIES, exit=[None, 950]),
}


def configs():
    for struct, g in GRID.items():
        for vals in itertools.product(*g.values()):
            yield struct, dict(zip(g.keys(), vals))


def day_pnls(day: Day):
    out = {}
    states = {m: entry_state(day, m) for m in ENTRIES}
    leg_cache = {}
    for struct, p in configs():
        st = states[p["entry"]]
        key = (struct, p["entry"], p.get("delta"), p.get("width"))
        if st is None:
            pnl = np.nan
        else:
            if key not in leg_cache:
                leg_cache[key] = legs_for(day, st, struct, p.get("delta"), p.get("width"))
            legs = leg_cache[key]
            pnl = np.nan if legs is None else run_trade(day, st, legs, p.get("stop"), p.get("exit"))
        out[(struct, str(p))] = pnl
    return out

# ----------------------------------------------------------------------------- evaluation

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="folder holding the cbbo-1m files (searched recursively)")
    ap.add_argument("--out", default="results_odte")
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import engine
    from run_all import walk_forward

    paths = find_cbbo(a.root)
    if not paths:
        sys.exit("No cbbo-1m files found under " + a.root)
    print(f"Loading {len(paths)} cbbo-1m files...")
    q = load_quotes(paths)
    if q.empty:
        sys.exit("No same-day-expiry option quotes found (check the files hold 0DTE SPX/SPXW options).")
    rows, days, diag = {}, [], []
    for d, g in q.groupby("day"):
        day = Day(g)
        if not np.isfinite(day.settle):
            print(f"  {d}: no usable parity spot, skipped")
            continue
        r_atm = 630 - M_OPEN
        atm = np.argmin(np.abs(day.K - day.spot[r_atm])) if np.isfinite(day.spot[r_atm]) else None
        diag.append({"day": d, "options": len(day.syms), "strikes": f"{day.K.min():.0f}-{day.K.max():.0f}",
                     "spot_open": round(np.nanmin(day.spot[:5]) if np.isfinite(day.spot[:5]).any() else np.nan, 1),
                     "settle": round(day.settle, 1), "close": f"{day.close_m // 60}:{day.close_m % 60:02d}",
                     "atm_spread_1030": round(day.ask[r_atm, atm] - day.bid[r_atm, atm], 2) if atm is not None else np.nan})
        rows[d] = day_pnls(day)
        days.append(d)
    dg = pd.DataFrame(diag)
    print(f"\n{len(days)} days usable, {days[0]} -> {days[-1]}. Sample:")
    print(dg.head(5).to_string(index=False))
    print(f"median options/day {dg.options.median():.0f}, median ATM bid-ask at 10:30 ${dg.atm_spread_1030.median():.2f}")

    pnl = pd.DataFrame(rows).T                      # days x configs
    pnl.index = pd.DatetimeIndex(pnl.index)
    traded = pnl.notna()
    pnl = pnl.fillna(0.0)
    os.makedirs(a.out, exist_ok=True)

    spx = pd.Series({pd.Timestamp(r["day"]): r["settle"] for r in diag}).sort_index()
    mkt = (spx.diff().fillna(0.0) * MULT)            # 1 SPX point = $100, for beta stripping

    summ = []
    for (struct, p) in pnl.columns:
        x = pnl[(struct, p)]; t = traded[(struct, p)]
        xs = x[t]
        if t.sum() < 20:
            continue
        eq = x.cumsum()
        summ.append({"strategy": struct, "params": p, "trades": int(t.sum()), "net_$": round(x.sum()),
                     "avg_$": round(xs.mean(), 1), "win%": round(100 * (xs > 0).mean(), 1),
                     "worst_day_$": round(xs.min()), "best_day_$": round(xs.max()),
                     "cvar5_$": round(xs[xs <= xs.quantile(0.05)].mean()),
                     "max_dd_$": round((eq - eq.cummax()).min()),
                     "sharpe": round(x.mean() / x.std() * np.sqrt(252), 2) if x.std() > 0 else 0.0})
    allc = pd.DataFrame(summ).sort_values("sharpe", ascending=False)
    allc.to_csv(f"{a.out}/all_configs.csv", index=False)

    wf_rows = []
    for struct in GRID:
        cols = [c for c in pnl.columns if c[0] == struct and traded[c].sum() >= 20]
        if not cols:
            continue
        mat = pnl[cols].copy(); mat.columns = [c[1] for c in cols]
        out = walk_forward(mat, mkt, first_train_months=2, test_months=1)
        if out is None:
            continue
        o, resid, beta, picks = out
        eq = o.cumsum()
        wf_rows.append({"strategy": struct, "wf_days": len(o), "wf_net_$": round(o.sum()),
                        "wf_avg_day_$": round(o.mean(), 1),
                        "wf_sharpe": round(o.mean() / o.std() * np.sqrt(252), 2) if o.std() > 0 else 0.0,
                        "wf_worst_day_$": round(o.min()), "wf_max_dd_$": round((eq - eq.cummax()).min()),
                        "wf_alpha_p": engine.bootstrap_pvalue(None, daily=resid),
                        "wf_param_changes": sum(1 for i in range(1, len(picks)) if picks[i][1] != picks[i - 1][1]),
                        "wf_last_pick": picks[-1][1],
                        "share_configs_profitable": round((pnl[cols].sum() > 0).mean(), 2)})
    wf = pd.DataFrame(wf_rows)
    wf["wf_alpha_p_bonf"] = np.minimum(1.0, wf["wf_alpha_p"] * len(wf))
    wf = wf.sort_values("wf_alpha_p")
    wf.to_csv(f"{a.out}/walk_forward.csv", index=False)

    with open(f"{a.out}/report.md", "w") as f:
        f.write(f"# 0DTE SPX backtest\n\n{len(days)} days, {days[0]} -> {days[-1]}. Fills at bid/ask, ${FEE:.2f}/contract/side, 1 lot.\n\n")
        f.write("## Walk-forward by strategy (params re-picked monthly from earlier days only)\n\n" + wf.to_markdown(index=False) + "\n\n")
        f.write("## Top 25 configurations over the full period (IN-SAMPLE: picked with hindsight)\n\n"
                + allc.head(25).to_markdown(index=False) + "\n\n")
        f.write("## Data check\n\n" + dg.to_markdown(index=False) + "\n")
    conf = wf[(wf.wf_alpha_p_bonf < 0.10) & (wf.wf_sharpe > 0.8)]
    cand = wf[(wf.wf_alpha_p < 0.05) & ~wf.index.isin(conf.index)]
    with open(f"{a.out}/report.md", "a") as f:
        f.write(f"\nCONFIRMED (Bonferroni p < 0.10): {', '.join(conf.strategy) or 'none'}\n"
                f"CANDIDATES (raw p < 0.05): {', '.join(cand.strategy) or 'none'}\n")
    print("\nWalk-forward by strategy:")
    print(wf.to_string(index=False))
    print("\nTop 10 configurations, full period (in-sample, hindsight-picked):")
    print(allc.head(10).to_string(index=False))
    print(f"\nCONFIRMED (Bonferroni p < 0.10): {', '.join(conf.strategy) or 'none'};  "
          f"CANDIDATES (raw p < 0.05): {', '.join(cand.strategy) or 'none'}")
    print(f"Report: {a.out}/report.md")


if __name__ == "__main__":
    main()
