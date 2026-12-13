"""Run every strategy x parameter set x timeframe; pick params in-sample, judge out-of-sample.

Usage:
  python3 run_all.py PATH_TO_ES_DATA.csv [--tz America/Chicago] [--is-frac 0.6] [--mes]

Outputs (in ./results): all_runs.csv, summary.csv (best IS params per strategy/timeframe with OOS stats),
shortlist.csv (survivors of the robustness filters), report.md.
"""
from __future__ import annotations

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import data
import engine
import strategies as S

warnings.filterwarnings("ignore")
DATASETS: dict[str, pd.DataFrame] = {}
SPLIT: pd.Timestamp | None = None
PV = engine.POINT_VALUE


def build_datasets(raw: pd.DataFrame) -> dict[str, pd.DataFrame]:
    mins = data.bar_minutes(raw)
    out = {}
    if mins >= 60 * 20:  # already daily
        out["1D"] = raw
        return out
    out["1D"] = data.resample(raw, "1D")
    out["60m"] = data.resample(raw, "60min") if mins < 60 else raw
    if mins <= 15:
        out["15m"] = data.resample(raw, "15min") if mins < 15 else raw
    if mins <= 5:
        r5 = data.resample(raw, "5min") if mins < 5 else raw
        out["rth5m"] = data.rth(r5)
    return out


def timeframes_for(kind: str):
    if kind == "daily":
        return ["1D"]
    if kind == "intraday":
        return ["rth5m"]
    return ["1D", "60m", "15m"]


def _init(ds, split, pv):
    global DATASETS, SPLIT, PV
    DATASETS, SPLIT, PV = ds, split, pv


def _eval(job):
    name, tf, params = job
    fn = S.REGISTRY[name][0]
    df = DATASETS[tf]
    try:
        sig = fn(df, **params)
    except Exception as e:  # noqa: BLE001
        return {"strategy": name, "tf": tf, "params": str(params), "error": repr(e)}
    if sig is None:
        return None
    res = engine.run(df, sig, point_value=PV)
    ins, oos = res[res.index < SPLIT], res[res.index >= SPLIT]
    row = {"strategy": name, "tf": tf, "params": str(params)}
    for tag, part in (("is", ins), ("oos", oos), ("all", res)):
        st = engine.stats(part)
        for k, v in st.items():
            if k != "label":
                row[f"{tag}_{k}"] = v
    row["_daily"] = res["pnl"].groupby(res.index.date).sum()
    return row


def walk_forward(daily: pd.DataFrame, mkt_daily: pd.Series, first_train_months=6, test_months=3):
    """Anchored walk-forward over one family. daily: columns = param sets, index = dates (daily P&L).
    At each step pick the param set with the best Sharpe on all data so far, trade it for the next
    `test_months`. Returns stitched out-of-sample daily P&L, beta-stripped residual, and picks."""
    idx = pd.DatetimeIndex(daily.index)
    start = idx[0] + pd.DateOffset(months=first_train_months)
    oos, picks = [], []
    t = start
    while t < idx[-1]:
        t_end = t + pd.DateOffset(months=test_months)
        train = daily[idx < t]
        sd = train.std().replace(0, np.nan)
        active = (train != 0).sum() >= 15
        score = (train.mean() / sd).where(active)
        if score.notna().any():
            best = score.idxmax()
            picks.append((t.date(), best))
            oos.append(daily.loc[(idx >= t) & (idx < t_end), best])
        t = t_end
    if not oos:
        return None
    o = pd.concat(oos)
    m = mkt_daily.reindex(o.index).fillna(0.0)
    beta = max(float(np.cov(o, m)[0, 1] / m.var()), 0.0) if m.var() > 0 and o.std() > 0 else 0.0
    return o, o - beta * m, beta, picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--tz", default=None, help="timezone of naive timestamps in the file (default UTC)")
    ap.add_argument("--is-frac", type=float, default=0.6)
    ap.add_argument("--mes", action="store_true", help="size as MES ($5/pt) instead of ES ($50/pt)")
    ap.add_argument("--only", default="", help="comma-separated strategy names")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results")
    a = ap.parse_args()

    pv = 5.0 if a.mes else 50.0
    raw = data.load(a.path, tz=a.tz)
    print(f"Loaded {len(raw):,} bars {raw.index[0]} -> {raw.index[-1]}  (median bar {data.bar_minutes(raw):.1f} min)")
    ds = build_datasets(raw)
    for k, v in ds.items():
        print(f"  {k:6s} {len(v):>8,} bars")
    t0, t1 = raw.index[0], raw.index[-1]
    split = t0 + (t1 - t0) * a.is_frac
    print(f"In-sample until {split.date()}, out-of-sample after.")

    names = [n for n in S.REGISTRY if not a.only or n in a.only.split(",")]
    jobs = []
    for n in names:
        _, g, kind = S.REGISTRY[n]
        for tf in timeframes_for(kind):
            if tf in ds:
                jobs += [(n, tf, p) for p in S.grid(g)]
    print(f"Evaluating {len(jobs):,} strategy/parameter/timeframe combinations...")

    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(ds, split, pv)) as ex:
        rows = [r for r in ex.map(_eval, jobs, chunksize=4) if r]
    dailies = {(r["strategy"], r["tf"], r["params"]): r.pop("_daily") for r in rows if "_daily" in r}
    allr = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    allr.to_csv(f"{a.out}/all_runs.csv", index=False)
    if "error" in allr:
        errs = allr[allr["error"].notna()]
        if len(errs):
            print(f"{len(errs)} runs errored, e.g.: {errs.iloc[0].to_dict()}")
        allr = allr[allr["error"].isna()].drop(columns="error")

    # Selection: best in-sample Sharpe per (strategy, tf), requiring enough trades to mean something.
    elig = allr[allr["is_trades"] >= 15]
    best = elig.sort_values("is_sharpe", ascending=False).groupby(["strategy", "tf"]).head(1)
    # Robustness: share of the family's parameter sets that are profitable out-of-sample.
    fam = allr.groupby(["strategy", "tf"]).agg(
        n_params=("params", "size"),
        oos_share_profitable=("oos_net_$", lambda x: round((x > 0).mean(), 2)),
        oos_median_sharpe=("oos_sharpe", "median"),
    ).reset_index()
    summ = best.merge(fam, on=["strategy", "tf"]).sort_values("oos_sharpe", ascending=False)
    summ.to_csv(f"{a.out}/summary.csv", index=False)

    # Significance of the out-of-sample edge AFTER removing market exposure (beta to buy&hold),
    # via a block bootstrap of daily P&L; then Bonferroni-adjust for the number of families tested.
    mkt = {tf: engine.run(df, pd.Series(1.0, index=df.index), point_value=pv) for tf, df in ds.items()}
    extra = []
    for _, r in summ.iterrows():
        df = ds[r.tf]
        sig = S.REGISTRY[r.strategy][0](df, **eval(r.params))
        res = engine.run(df, sig, point_value=pv)
        row = {}
        for tag, mask in (("is", res.index < split), ("oos", res.index >= split)):
            resid, beta = engine.alpha_daily(res[mask], mkt[r.tf][mask])
            row[f"{tag}_beta"] = round(beta, 2)
            row[f"{tag}_alpha_$/yr"] = round(resid.mean() * 252, 0)
            row[f"{tag}_alpha_p"] = engine.bootstrap_pvalue(None, daily=resid)
        extra.append(row)
    summ = pd.concat([summ.reset_index(drop=True), pd.DataFrame(extra)], axis=1)
    summ["oos_alpha_p_bonf"] = np.minimum(1.0, summ["oos_alpha_p"] * len(summ))
    summ = summ.sort_values(["oos_alpha_p", "oos_sharpe"], ascending=[True, False])
    summ.to_csv(f"{a.out}/summary.csv", index=False)

    short = summ[(summ.is_alpha_p < 0.10) & (summ.oos_alpha_p < 0.05) & (summ.oos_sharpe > 0.5)
                 & (summ.oos_pf > 1.15) & (summ.oos_trades >= 20) & (summ.oos_share_profitable >= 0.6)]
    short.to_csv(f"{a.out}/shortlist.csv", index=False)

    # ---- Walk-forward: the main test. Re-optimise every 3 months on all prior data, trade the next 3 months.
    mkt_d = {tf: m["pnl"].groupby(m.index.date).sum() for tf, m in mkt.items()}
    wf_rows, wf_series = [], {}
    for (name, tf), g in allr.groupby(["strategy", "tf"]):
        mat = pd.DataFrame({p: dailies[(name, tf, p)] for p in g["params"]}).fillna(0.0)
        mat.index = pd.DatetimeIndex(mat.index)
        md = mkt_d[tf].copy(); md.index = pd.DatetimeIndex(md.index)
        out = walk_forward(mat, md)
        if out is None:
            continue
        o, resid, beta, picks = out
        wf_series[f"{name}|{tf}"] = o
        sd = o.std()
        eq = o.cumsum()
        wf_rows.append({
            "strategy": name, "tf": tf,
            "wf_net_$": round(o.sum(), 0),
            "wf_sharpe": round(o.mean() / sd * np.sqrt(252), 2) if sd > 0 else 0.0,
            "wf_max_dd_$": round((eq - eq.cummax()).min(), 0),
            "wf_beta": round(beta, 2),
            "wf_alpha_$/yr": round(resid.mean() * 252, 0),
            "wf_alpha_p": engine.bootstrap_pvalue(None, daily=resid),
            "wf_days": len(o),
            "wf_param_changes": sum(1 for i in range(1, len(picks)) if picks[i][1] != picks[i - 1][1]),
            "wf_last_pick": picks[-1][1],
        })
    wf = pd.DataFrame(wf_rows)
    wf["wf_alpha_p_bonf"] = np.minimum(1.0, wf["wf_alpha_p"] * len(wf))
    wf = wf.merge(fam, on=["strategy", "tf"]).sort_values("wf_alpha_p")
    wf.to_csv(f"{a.out}/walk_forward.csv", index=False)
    pd.DataFrame(wf_series).to_csv(f"{a.out}/walk_forward_daily_pnl.csv")
    base = (wf.wf_sharpe > 0.8) & (wf.oos_share_profitable >= 0.5)
    wf_short = wf[base & (wf.wf_alpha_p_bonf < 0.10)]          # survives multiple-testing correction
    wf_cand = wf[base & (wf.wf_alpha_p < 0.05) & ~(wf.wf_alpha_p_bonf < 0.10)]  # promising, unproven
    wf_short.to_csv(f"{a.out}/wf_confirmed.csv", index=False)
    wf_cand.to_csv(f"{a.out}/wf_candidates.csv", index=False)
    wcols = ["strategy", "tf", "wf_net_$", "wf_sharpe", "wf_max_dd_$", "wf_beta", "wf_alpha_$/yr",
             "wf_alpha_p", "wf_alpha_p_bonf", "wf_param_changes", "wf_last_pick", "oos_share_profitable"]

    cols = ["strategy", "tf", "params", "is_sharpe", "oos_sharpe", "oos_net_$", "oos_trades", "oos_pf",
            "oos_win%", "oos_avg_trade_$", "oos_max_dd_$", "oos_share_profitable", "oos_beta", "oos_alpha_$/yr",
            "is_alpha_p", "oos_alpha_p", "oos_alpha_p_bonf"]
    bh = {tf: engine.stats(engine.run(df, pd.Series(1.0, index=df.index), point_value=pv)[lambda r: r.index >= split])
          for tf, df in ds.items() if tf == "1D"}
    with open(f"{a.out}/report.md", "w") as f:
        f.write(f"# ES strategy sweep\n\nData: {t0} -> {t1}; in-sample until {split.date()}.\n")
        f.write(f"Configurations tested: {len(allr):,} across {len(summ)} strategy/timeframe families.\n")
        f.write(f"Costs: {engine.SLIPPAGE_TICKS} tick slippage + ${engine.COMMISSION_SIDE} commission per side; ${pv}/pt.\n\n")
        f.write(f"Buy-and-hold (daily) out-of-sample: {bh.get('1D')}\n\n")
        f.write("## Walk-forward CONFIRMED (Bonferroni-adjusted alpha p < 0.10)\n\n")
        f.write(wf_short[wcols].to_markdown(index=False) if len(wf_short) else "_Nothing passed._\n")
        f.write(f"\n\n## Walk-forward CANDIDATES (raw p < 0.05; with {len(wf)} families ~{0.05*len(wf):.0f} pass by luck alone)\n\n")
        f.write(wf_cand[wcols].to_markdown(index=False) if len(wf_cand) else "_None._\n")
        f.write("\n\n## Walk-forward, every family\n\n" + wf[wcols].to_markdown(index=False) + "\n\n")
        f.write("## Single split shortlist (passed every filter)\n\n")
        f.write(short[cols].to_markdown(index=False) if len(short) else "_Nothing passed._\n")
        f.write("\n\n## Every family: best in-sample params, judged out-of-sample\n\n")
        f.write(summ[cols].to_markdown(index=False))
    print(f"\nTop 15 by out-of-sample alpha significance (params chosen in-sample):")
    print(summ[cols].head(15).to_string(index=False))
    print("\nWalk-forward, top 15 by alpha significance:")
    print(wf[wcols].head(15).to_string(index=False))
    print(f"\nSingle-split shortlist: {len(short)}; walk-forward confirmed: {len(wf_short)}, candidates: {len(wf_cand)}. Report: {a.out}/report.md")


if __name__ == "__main__":
    main()
