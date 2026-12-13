"""Order-flow strategy sweep on the per-minute features from of_build.py, judged by walk-forward.

  python3 of_run.py /Users/you/ES_MBO            # builds of_1m.parquet if missing, then runs
  python3 of_run.py --features of_1m.parquet     # run on features already built

All strategies trade the front ES contract during regular hours (09:30-16:00 ET) and are flat by the
close, so contract rolls never fall inside a trade. Signals use data up to a bar's close and fill at
the next bar's open; costs are 1 tick slippage + $2.25 commission per side.
"""
from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import engine
from run_all import walk_forward
from strategies import atr, flat_eod

warnings.filterwarnings("ignore")
TZ = "America/New_York"

# ----------------------------------------------------------------------------- data

def load_features(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["minute"] = pd.to_datetime(df["minute"], utc=True).dt.tz_convert(TZ)
    # front contract = previous session's volume leader (no lookahead); session rolls at 18:00 ET
    sess = (df["minute"] + pd.Timedelta(hours=6)).dt.date
    vol = df.groupby([sess, "symbol"])["volume"].sum().unstack(fill_value=0)
    leader = vol.idxmax(axis=1)
    front = leader.shift(1).fillna(leader.iloc[0])
    df = df[df["symbol"].values == sess.map(front).values]
    df = df.set_index("minute").sort_index()
    return df[~df.index.duplicated()]


def rth_bars(m1: pd.DataFrame, minutes: int) -> pd.DataFrame:
    r = m1.between_time("09:30", "15:59").copy()
    if minutes == 1:
        out = r
    else:
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        agg.update({c: "sum" for c in ["volume", "ntrades", "buy", "sell", "lbuy", "lsell",
                                       "bid_add", "bid_cxl", "ask_add", "ask_cxl"]})
        out = r.resample(f"{minutes}min", label="left", closed="left").agg(agg).dropna(subset=["open"])
        out = out.between_time("09:30", "15:59")
    out["delta"] = out["buy"] - out["sell"]
    out["bigdelta"] = out["lbuy"] - out["lsell"]
    out["liq"] = (out["bid_add"] - out["bid_cxl"]) - (out["ask_add"] - out["ask_cxl"])
    day = pd.Series(out.index.date, index=out.index)
    out["cvd"] = out["delta"].groupby(day).cumsum()
    tp = (out.high + out.low + out.close) / 3
    out["vwap"] = (tp * out.volume).groupby(day).cumsum() / out.volume.groupby(day).cumsum().replace(0, np.nan)
    return out

# ----------------------------------------------------------------------------- helpers

def z(x: pd.Series, n=500) -> pd.Series:
    return (x - x.rolling(n, min_periods=n // 2).mean()) / x.rolling(n, min_periods=n // 2).std()


def events_hold(long_ev, short_ev, hold: int) -> pd.Series:
    """Enter on an event when flat, hold exactly `hold` bars, then flat until the next event."""
    le, se = np.asarray(long_ev, bool), np.asarray(short_ev, bool)
    out = np.zeros(len(le))
    p, left = 0.0, 0
    for i in range(len(le)):
        if left == 0:
            p = 1.0 if le[i] else (-1.0 if se[i] else 0.0)
            left = hold if p else 0
        else:
            left -= 1
            if left == 0:
                p = 0.0
                if le[i]: p, left = 1.0, hold
                elif se[i]: p, left = -1.0, hold
        out[i] = p
    return pd.Series(out, index=long_ev.index)


def finish(sig, df, mode):
    if mode == "long": sig = sig.clip(lower=0)
    elif mode == "short": sig = sig.clip(upper=0)
    return flat_eod(sig.reindex(df.index).fillna(0.0))

# ----------------------------------------------------------------------------- strategies

def delta_momentum(df, look, zk, hold, mode):
    """Strong net aggressive buying (selling) over `look` bars -> go with it."""
    s = z(df["delta"].rolling(look).sum())
    return finish(events_hold(s > zk, s < -zk, hold), df, mode)


def delta_fade(df, look, zk, hold, mode):
    """Extreme aggression -> exhaustion, trade against it."""
    s = z(df["delta"].rolling(look).sum())
    return finish(events_hold(s < -zk, s > zk, hold), df, mode)


def divergence(df, look, hold, mode):
    """Price at a new `look`-bar low while net delta over the window is positive (sellers absorbed) -> long."""
    d = df["delta"].rolling(look).sum()
    newlo = df["close"] <= df["low"].rolling(look).min().shift(1)
    newhi = df["close"] >= df["high"].rolling(look).max().shift(1)
    return finish(events_hold(newlo & (d > 0), newhi & (d < 0), hold), df, mode)


def absorption(df, look, zk, hold, mode):
    """Heavy one-sided aggression that fails to move price -> trade with the passive side."""
    s = z(df["delta"].rolling(look).sum())
    move = (df["close"] - df["close"].shift(look)).abs()
    quiet = move < 0.5 * atr(df, 20) * np.sqrt(look)
    return finish(events_hold(quiet & (s < -zk), quiet & (s > zk), hold), df, mode)


def liquidity(df, look, zk, hold, mode):
    """Net resting bids added near price vs asks (book building on one side) -> follow."""
    s = z(df["liq"].rolling(look).sum())
    return finish(events_hold(s > zk, s < -zk, hold), df, mode)


def big_trades(df, look, zk, hold, mode):
    """Net aggressive volume from large prints -> follow."""
    s = z(df["bigdelta"].rolling(look).sum())
    return finish(events_hold(s > zk, s < -zk, hold), df, mode)


def flow_trend(df, n, mode):
    """Cumulative delta above its EMA and price above VWAP -> long (and the mirror short)."""
    up = (df["cvd"] > df["cvd"].ewm(span=n, adjust=False).mean()) & (df["close"] > df["vwap"])
    dn = (df["cvd"] < df["cvd"].ewm(span=n, adjust=False).mean()) & (df["close"] < df["vwap"])
    return finish(pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=df.index), df, mode)


def open_delta(df, minutes, mode):
    """Net delta over the first `minutes` of the session -> hold that direction to the close."""
    day = pd.Series(df.index.date, index=df.index)
    t = df.index.hour * 60 + df.index.minute - 570
    bar = int(round((df.index[1] - df.index[0]).total_seconds() / 60)) if len(df) > 1 else 5
    first = pd.Series(t < minutes, index=df.index)
    d = df["delta"].where(first).groupby(day).transform("sum")
    trig = pd.Series(t == minutes - bar, index=df.index)
    sig = np.sign(d).where(trig).groupby(day).ffill().fillna(0.0)
    return finish(sig, df, mode)


M3 = ["both", "long", "short"]
EV = dict(look=[1, 3, 6, 12], zk=[1.5, 2.0, 2.5], hold=[1, 3, 6, 12], mode=M3)
REGISTRY = {
    "delta_momentum": (delta_momentum, EV),
    "delta_fade": (delta_fade, EV),
    "divergence": (divergence, dict(look=[6, 12, 24], hold=[1, 3, 6, 12], mode=M3)),
    "absorption": (absorption, EV),
    "liquidity": (liquidity, EV),
    "big_trades": (big_trades, EV),
    "flow_trend": (flow_trend, dict(n=[6, 12, 24], mode=M3)),
    "open_delta": (open_delta, dict(minutes=[15, 30, 60], mode=M3)),
}
TIMEFRAMES = [1, 5, 15]

# ----------------------------------------------------------------------------- runner

DS: dict = {}
SPLIT = None


def _init(ds, split):
    global DS, SPLIT
    DS, SPLIT = ds, split


def _eval(job):
    name, tf, params = job
    if name == "open_delta" and tf == 1:
        return None
    df = DS[tf]
    try:
        sig = REGISTRY[name][0](df, **params)
    except Exception as e:  # noqa: BLE001
        return {"strategy": name, "tf": f"{tf}m", "params": str(params), "error": repr(e)}
    res = engine.run(df, sig)
    row = {"strategy": name, "tf": f"{tf}m", "params": str(params)}
    for tag, part in (("is", res[res.index < SPLIT]), ("oos", res[res.index >= SPLIT]), ("all", res)):
        for k, v in engine.stats(part).items():
            if k != "label":
                row[f"{tag}_{k}"] = v
    row["_daily"] = res["pnl"].groupby(res.index.date).sum()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="*", help="MBO folders (used to build features if --features is missing)")
    ap.add_argument("--features", default="of_1m.parquet")
    ap.add_argument("--out", default="results_orderflow")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    if not os.path.exists(a.features):
        if not a.roots:
            sys.exit(f"{a.features} not found; pass the MBO folder to build it.")
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "of_build.py"),
                        *a.roots, "--out", a.features], check=True)

    m1 = load_features(a.features)
    ds = {tf: rth_bars(m1, tf) for tf in TIMEFRAMES}
    days = sorted(set(ds[1].index.date))
    print(f"Front-contract RTH data: {days[0]} -> {days[-1]}, {len(days)} sessions; "
          + ", ".join(f"{tf}m={len(v):,} bars" for tf, v in ds.items()))
    if len(days) < 200:
        print("WARNING: under ~200 sessions; walk-forward needs 6 months to train and results will be thin.")
    t0, t1 = ds[1].index[0], ds[1].index[-1]
    split = t0 + (t1 - t0) * 0.6

    jobs = [(n, tf, dict(zip(g, v))) for n, (_, g) in REGISTRY.items() for tf in TIMEFRAMES
            for v in itertools.product(*g.values())]
    print(f"Evaluating {len(jobs):,} order-flow strategy/parameter/timeframe combinations...")
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(ds, split)) as ex:
        rows = [r for r in ex.map(_eval, jobs, chunksize=4) if r]
    errs = [r for r in rows if "error" in r]
    if errs:
        print(f"{len(errs)} runs errored, e.g. {errs[0]}")
    rows = [r for r in rows if "error" not in r]
    dailies = {(r["strategy"], r["tf"], r["params"]): r.pop("_daily") for r in rows}
    allr = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    allr.to_csv(f"{a.out}/all_runs.csv", index=False)

    fam = allr.groupby(["strategy", "tf"]).agg(
        n_params=("params", "size"),
        oos_share_profitable=("oos_net_$", lambda x: round((x > 0).mean(), 2))).reset_index()
    mkt = {f"{tf}m": engine.run(df, pd.Series(1.0, index=df.index)) for tf, df in ds.items()}
    mkt_d = {k: m["pnl"].groupby(m.index.date).sum() for k, m in mkt.items()}

    wf_rows = []
    for (name, tf), g in allr.groupby(["strategy", "tf"]):
        mat = pd.DataFrame({p: dailies[(name, tf, p)] for p in g["params"]}).fillna(0.0)
        mat.index = pd.DatetimeIndex(mat.index)
        md = mkt_d[tf].copy(); md.index = pd.DatetimeIndex(md.index)
        out = walk_forward(mat, md)
        if out is None:
            continue
        o, resid, beta, picks = out
        sd, eq = o.std(), o.cumsum()
        best_all = g.sort_values("all_sharpe", ascending=False).iloc[0]
        wf_rows.append({
            "strategy": name, "tf": tf,
            "wf_net_$": round(o.sum(), 0),
            "wf_sharpe": round(o.mean() / sd * np.sqrt(252), 2) if sd > 0 else 0.0,
            "wf_max_dd_$": round((eq - eq.cummax()).min(), 0),
            "wf_beta": round(beta, 2),
            "wf_alpha_$/yr": round(resid.mean() * 252, 0),
            "wf_alpha_p": engine.bootstrap_pvalue(None, daily=resid),
            "wf_param_changes": sum(1 for i in range(1, len(picks)) if picks[i][1] != picks[i - 1][1]),
            "wf_last_pick": picks[-1][1],
            "trades_full_period_best": int(best_all["all_trades"]),
            "avg_trade_$_best": best_all["all_avg_trade_$"],
        })
    if not wf_rows:
        sys.exit("Not enough history for walk-forward (needs > 6 months).")
    wf = pd.DataFrame(wf_rows)
    wf["wf_alpha_p_bonf"] = np.minimum(1.0, wf["wf_alpha_p"] * len(wf))
    wf = wf.merge(fam, on=["strategy", "tf"]).sort_values("wf_alpha_p")
    wf.to_csv(f"{a.out}/walk_forward.csv", index=False)
    base = (wf.wf_sharpe > 0.8) & (wf.oos_share_profitable >= 0.5)
    conf = wf[base & (wf.wf_alpha_p_bonf < 0.10)]
    cand = wf[base & (wf.wf_alpha_p < 0.05) & ~(wf.wf_alpha_p_bonf < 0.10)]
    cols = ["strategy", "tf", "wf_net_$", "wf_sharpe", "wf_max_dd_$", "wf_alpha_$/yr", "wf_alpha_p", "wf_alpha_p_bonf",
            "wf_param_changes", "wf_last_pick", "avg_trade_$_best", "oos_share_profitable"]
    with open(f"{a.out}/report.md", "w") as f:
        f.write(f"# ES order-flow sweep\n\nRTH front contract {days[0]} -> {days[-1]} ({len(days)} sessions). "
                f"{len(allr):,} configurations across {len(wf)} strategy/timeframe families.\n"
                "Costs: 1 tick + $2.25/side, $50/pt. Walk-forward: re-pick params every 3 months on prior data.\n\n")
        f.write("## CONFIRMED (Bonferroni-adjusted p < 0.10)\n\n" + (conf[cols].to_markdown(index=False) if len(conf) else "_None._") + "\n\n")
        f.write(f"## CANDIDATES (raw p < 0.05; ~{0.05*len(wf):.0f} expected by luck)\n\n"
                + (cand[cols].to_markdown(index=False) if len(cand) else "_None._") + "\n\n")
        f.write("## All families (walk-forward)\n\n" + wf[cols].to_markdown(index=False) + "\n")
    print("\nWalk-forward, all families (best first):")
    print(wf[cols].to_string(index=False))
    print(f"\nConfirmed: {len(conf)}, candidates: {len(cand)}. Report: {a.out}/report.md")


if __name__ == "__main__":
    main()
