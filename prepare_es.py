"""Build one back-adjusted front-month ES 1-minute series from Databento (or similar) bar files.

Usage:
  python3 prepare_es.py /path/to/es_1m [--out es_1m_continuous.csv] [--inspect]

Input: a file or a folder of .dbn / .dbn.zst / .csv / .csv.zst / .parquet files (read-only; nothing is
written next to the input). Handles:
  * several instruments in one file (outright contracts, calendar spreads, Databento continuous symbols)
  * ts_event as UTC nanoseconds or ISO strings
  * fixed-point prices (1e-9 units) as well as decimal prices
Spreads (symbols with '-' / ':' / spaces) are dropped. The front month is the contract with the most
volume in the previous session (never rolling back to an earlier contract), and earlier prices are
shifted by the price difference between the two contracts at the roll (Panama back-adjustment), so the
series has no fake roll gaps. Output timestamps are UTC (run_all.py ... --tz UTC).
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

MONTHS = "FGHJKMNQUVXZ"
OUTRIGHT = re.compile(r"^([A-Z]{1,3})([FGHJKMNQUVXZ])(\d{1,2})$")


def read_any(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith((".dbn", ".dbn.zst")):
        import databento as db  # pip install databento

        df = db.DBNStore.from_file(path).to_df(price_type="float", pretty_ts=True)
    elif p.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, compression="zstd" if p.endswith(".zst") else "infer")
    if isinstance(df.index, pd.DatetimeIndex) or df.index.name in ("ts_event", "ts_recv"):
        df = df.reset_index()
    return df


def find_files(src: str) -> list[str]:
    if os.path.isfile(src):
        return [src]
    pats = ["*.dbn", "*.dbn.zst", "*.csv", "*.csv.zst", "*.parquet"]
    files = sorted({f for pat in pats for f in glob.glob(os.path.join(src, "**", pat), recursive=True)})
    if not files:
        sys.exit(f"No bar files found under {src}")
    return files


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower(): c for c in df.columns}
    tcol = next((cols[c] for c in ("ts_event", "datetime", "timestamp", "time", "date") if c in cols), None)
    if tcol is None:
        raise ValueError(f"no timestamp column in {list(df.columns)}")
    s = df[tcol]
    if pd.api.types.is_numeric_dtype(s):
        ts = pd.to_datetime(s, unit="ns" if s.iloc[0] > 1e17 else "ms" if s.iloc[0] > 1e11 else "s", utc=True)
    else:
        ts = pd.to_datetime(s, utc=True, format="mixed")
    out = pd.DataFrame({"ts": ts})
    for k in ("open", "high", "low", "close", "volume"):
        if k not in cols:
            raise ValueError(f"no '{k}' column in {list(df.columns)}")
        out[k] = pd.to_numeric(df[cols[k]], errors="coerce").values
    if out["close"].median() > 1e6:  # Databento fixed-point (1e-9)
        out[["open", "high", "low", "close"]] /= 1e9
    out["symbol"] = df[cols["symbol"]].astype(str).values if "symbol" in cols else ""
    out["iid"] = df[cols["instrument_id"]].values if "instrument_id" in cols else out["symbol"]
    return out


def expiry_key(sym: str, first_seen: pd.Timestamp) -> float:
    m = OUTRIGHT.match(sym)
    if not m:
        return np.nan
    mon = MONTHS.index(m.group(2)) + 1
    yd = int(m.group(3))
    if len(m.group(3)) == 2:
        year = 2000 + yd
    else:  # one-digit year: the first year >= first_seen.year - 1 ending in that digit
        year = first_seen.year - 1
        while year % 10 != yd:
            year += 1
    return year * 12 + mon


def session_date(ts: pd.Series) -> pd.Series:
    # CME Globex session 18:00 ET -> 17:00 ET, labelled by trade date.
    return (ts.dt.tz_convert("America/New_York") + pd.Timedelta(hours=6)).dt.normalize().dt.tz_localize(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--out", default="es_1m_continuous.csv")
    ap.add_argument("--root", default="ES", help="product root to keep when symbols are present")
    ap.add_argument("--inspect", action="store_true", help="only describe the input, write nothing")
    a = ap.parse_args()

    files = find_files(a.src)
    print(f"{len(files)} file(s), e.g. {files[:3]}")
    first = read_any(files[0])
    print("columns:", list(first.columns))
    print(first.head(3).to_string())
    if a.inspect:
        df = pd.concat([normalize(read_any(f)) for f in files], ignore_index=True)
        print("\nrows:", len(df), " range:", df.ts.min(), "->", df.ts.max())
        print("symbols (top 30 by rows):")
        print(df.groupby("symbol").agg(rows=("ts", "size"), vol=("volume", "sum"),
                                       first=("ts", "min"), last=("ts", "max"))
              .sort_values("rows", ascending=False).head(30).to_string())
        return

    df = pd.concat([normalize(read_any(f)) for f in files], ignore_index=True)
    df = df.dropna(subset=["open", "high", "low", "close"])
    n0 = len(df)

    has_sym = (df.symbol != "").any()
    if has_sym:
        spread = df.symbol.str.contains(r"[-:\s]", regex=True)
        df = df[~spread]
        outright = df.symbol.str.match(OUTRIGHT)
        if outright.any():
            df = df[outright & df.symbol.str.startswith(a.root)]
        print(f"dropped {n0 - len(df)} rows of spreads/other instruments; "
              f"{df.symbol.nunique()} symbol(s) kept: {sorted(df.symbol.unique())[:20]}")
    df = df.sort_values(["ts", "iid"]).drop_duplicates(["ts", "iid"], keep="last").reset_index(drop=True)
    df["sdate"] = session_date(df.ts)

    contracts = df.groupby("iid").agg(sym=("symbol", "first"), first=("ts", "min"))
    contracts["exp"] = [expiry_key(s, f) for s, f in zip(contracts.sym, contracts["first"])]
    if contracts.exp.isna().any():  # no parseable symbol: order by when each contract peaked in volume
        dv = df.groupby(["iid", "sdate"]).volume.sum()
        peak = dv.groupby(level=0).idxmax().map(lambda x: x[1])
        contracts["exp"] = contracts.index.map(peak).astype("int64")
    rank = contracts.exp.rank(method="dense").astype(int)

    if len(contracts) == 1:
        front = pd.Series(contracts.index[0], index=sorted(df.sdate.unique()))
    else:
        dv = df.groupby(["sdate", "iid"]).volume.sum().unstack().fillna(0)
        leader_rank = dv.idxmax(axis=1).map(rank)
        # decide on the previous session's volume, never roll back to an earlier contract
        use_rank = leader_rank.shift(1).fillna(leader_rank.iloc[0]).astype(int)
        # if that contract barely traded this session (expiring), take this session's leader
        rank_vol = dv.rename(columns=rank).T.groupby(level=0).sum().T
        dead = np.array([rank_vol.at[d, r] < 0.1 * rank_vol.loc[d].max() for d, r in use_rank.items()])
        use_rank = use_rank.where(~dead, leader_rank).cummax()
        by_rank = {r: i for i, r in rank.items()}
        front = use_rank.map(by_rank)

    df["front"] = df.sdate.map(front)
    cont = df[df.iid == df.front].copy().sort_values("ts").reset_index(drop=True)

    # back-adjust: at each roll, gap = new - old close at the last minute both traded before the switch
    rolls = []
    seg = (cont.iid != cont.iid.shift()).cumsum()
    starts = cont.groupby(seg).ts.min().iloc[1:]
    piv = df.pivot_table(index="ts", columns="iid", values="close", aggfunc="last")
    adj = np.zeros(len(cont))
    for t0 in starts:
        new = cont.loc[cont.ts == t0, "iid"].iloc[0]
        old = cont.loc[cont.ts < t0, "iid"].iloc[-1]
        both = piv.loc[piv.index < t0, [old, new]].dropna()
        if len(both):
            tref = both.index[-1]
            gap = both.iloc[-1][new] - both.iloc[-1][old]
            how = "overlap close"
        else:
            tref = t0
            gap = cont.loc[cont.ts == t0, "open"].iloc[0] - cont.loc[cont.ts < t0, "close"].iloc[-1]
            how = "NO OVERLAP: open-vs-prior-close"
        adj[(cont.ts < t0).values] += gap
        rolls.append((t0, contracts.sym.get(old, old), contracts.sym.get(new, new), gap, tref, how))
    for c in ("open", "high", "low", "close"):
        cont[c] = cont[c] + adj

    out = cont[["ts", "open", "high", "low", "close", "volume"]].copy()
    out["contract"] = cont.iid.map(contracts.sym).values if has_sym else cont.iid.astype(str).values
    out.insert(0, "datetime", out.pop("ts").dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
    out.to_csv(a.out, index=False)

    # sanity report
    ts = pd.to_datetime(out.datetime, utc=True)
    sd = session_date(ts)
    per_day = sd.value_counts()
    ret = out.close.diff().abs()
    print(f"\nwrote {a.out}: {len(out):,} bars, {ts.min()} -> {ts.max()} UTC, {per_day.size} sessions")
    print(f"bars/session: median {per_day.median():.0f} (full Globex day ~1380), "
          f"min {per_day.min()}, max {per_day.max()}")
    print(f"adjusted close range {out.close.min():.2f} .. {out.close.max():.2f}; "
          f"raw last close {cont.close.iloc[-1]:.2f}")
    big = ret.nlargest(5)
    print("largest 1-min close moves (pts):", ", ".join(f"{v:.2f}@{out.datetime[i]}" for i, v in big.items()))
    print(f"{len(rolls)} roll(s):")
    for t0, o, n, g, tref, how in rolls:
        print(f"  {t0}  {o} -> {n}  gap {g:+.2f} pts ({how} @ {tref})")


if __name__ == "__main__":
    main()
