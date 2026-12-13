"""Stream Databento MBO files and aggregate order-flow features per minute per ES contract.

Reads every MBO file (DBN / DBN.zst, or CSV/Parquet with the same columns) under the given folders, in
chunks, so files of any size work in bounded memory. Writes one Parquet file, one row per (minute, contract):

  open high low close volume ntrades     trade prices (from action 'T')
  buy sell                               aggressor buy / sell volume (side 'B' / 'A' on trades)
  lbuy lsell                             same, trades of size >= --large lots
  bid_add bid_cxl ask_add ask_cxl        resting-order flow within --near ticks of the last trade price

Snapshot records (flags & 32) are skipped so the daily book snapshot doesn't count as new orders.
Spreads and other instruments are dropped (outright ES contracts only). Input files are only read.
Each input file's result is cached in --cache, so an interrupted run resumes where it stopped.

  python3 of_build.py /Users/you/ES_MBO --out of_1m.parquet
  python3 of_build.py /Users/you/ES_MBO --inspect
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time

import numpy as np
import pandas as pd

TICK = 0.25
F_SNAPSHOT = 32
OUTRIGHT = re.compile(r"^ES[FGHJKMNQUVXZ]\d{1,2}$")
SUMS = ["volume", "ntrades", "buy", "sell", "lbuy", "lsell", "bid_add", "bid_cxl", "ask_add", "ask_cxl"]


# ----------------------------------------------------------------------------- file discovery

def find_files(roots):
    out = []
    for root in roots:
        if os.path.isfile(root):
            out.append(root)
            continue
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if fn.startswith("."):
                    continue
                if fn.endswith((".dbn", ".dbn.zst")) or (("mbo" in fn.lower()) and fn.endswith((".csv", ".csv.zst", ".parquet"))):
                    out.append(os.path.join(dp, fn))
    return sorted(set(out))


def describe(path):
    """(schema, start, end) for a DBN file; ('mbo?', None, None) for CSV/Parquet."""
    if path.endswith((".dbn", ".dbn.zst")):
        import databento as db
        st = db.DBNStore.from_file(path)
        ts = lambda x: None if x is None else (pd.Timestamp(x).tz_localize("UTC") if pd.Timestamp(x).tzinfo is None
                                               else pd.Timestamp(x).tz_convert("UTC"))
        return str(st.schema.value if hasattr(st.schema, "value") else st.schema).lower(), ts(st.start), ts(st.end)
    return "mbo?", None, None


def chunks(path, size):
    """Yield raw DataFrame chunks (used by --inspect)."""
    if path.endswith((".dbn", ".dbn.zst")):
        import databento as db
        st = db.DBNStore.from_file(path)
        for df in st.to_df(count=size, price_type="float", map_symbols=True):
            yield df
    elif path.endswith(".parquet"):
        yield pd.read_parquet(path)
    else:
        for df in pd.read_csv(path, chunksize=size):
            yield df


class Symbols:
    """Maps (instrument_id, UTC day) -> small integer code for outright ES contracts, -1 for anything else."""

    def __init__(self, metadata=None):
        self.names: list[str] = []
        self.code_of: dict[str, int] = {}
        self.cache: dict[int, int] = {}
        self.im = None
        if metadata is not None:
            from databento.common.symbology import InstrumentMap
            self.im = InstrumentMap()
            self.im.insert_metadata(metadata)

    def code(self, name):
        if name is None or not OUTRIGHT.match(str(name)):
            return -1
        if name not in self.code_of:
            self.code_of[name] = len(self.names)
            self.names.append(name)
        return self.code_of[name]

    def codes_for(self, iid: np.ndarray, day: np.ndarray) -> np.ndarray:
        import datetime as dt
        key = iid.astype(np.int64) * 100_000 + day
        uk, inv = np.unique(key, return_inverse=True)
        out = np.empty(len(uk), dtype=np.int64)
        for j, k in enumerate(uk):
            k = int(k)
            if k not in self.cache:
                i, dd = divmod(k, 100_000)
                name = self.im.resolve(i, dt.date(1970, 1, 1) + dt.timedelta(days=dd)) if self.im else str(i)
                self.cache[k] = self.code(name)
            out[j] = self.cache[k]
        return out[inv]


def arrays(path, size):
    """Yield (arrays dict, Symbols) per chunk with fields ts, code, act, side, px, sz, flags."""
    if path.endswith((".dbn", ".dbn.zst")):
        import databento as db
        st = db.DBNStore.from_file(path)
        syms = Symbols(st.metadata)
        for a in st.to_ndarray(count=size):
            if len(a) == 0:
                continue
            if "action" not in a.dtype.names:
                continue
            ts = a["ts_event"].astype(np.int64)
            pr = a["price"]
            px = np.where(pr == np.iinfo(np.int64).max, np.nan, pr / 1e9)
            yield dict(ts=ts, code=syms.codes_for(a["instrument_id"], ts // 86_400_000_000_000),
                       act=a["action"].view(np.uint8), side=a["side"].view(np.uint8), px=px,
                       sz=a["size"].astype(np.float64), flags=a["flags"]), syms
    else:
        syms = Symbols(None)
        src = [pd.read_parquet(path)] if path.endswith(".parquet") else pd.read_csv(path, chunksize=size)
        for df in src:
            ts = pd.to_datetime(df["ts_event"], utc=True).astype("int64").to_numpy()
            names = df["symbol"].astype(str) if "symbol" in df else df["instrument_id"].astype(str)
            cmap = {n: syms.code(n) if "symbol" in df else syms.code("ESZ9") for n in names.unique()}
            yield dict(ts=ts, code=names.map(cmap).to_numpy(np.int64),
                       act=df["action"].astype(str).str[0].map(ord).to_numpy(np.uint8),
                       side=df["side"].astype(str).str[0].map(ord).to_numpy(np.uint8),
                       px=df["price"].to_numpy(float), sz=df["size"].to_numpy(float),
                       flags=df["flags"].to_numpy(np.uint8) if "flags" in df else np.zeros(len(df), np.uint8)), syms

# ----------------------------------------------------------------------------- aggregation

A_, C_, T_, B_, S_ = ord("A"), ord("C"), ord("T"), ord("B"), ord("A")


def agg_chunk(x: dict, names: list, state: dict, seq0: int, large: int, near: int) -> pd.DataFrame:
    keep = (x["code"] >= 0) & ((x["flags"] & F_SNAPSHOT) == 0)
    if not keep.any():
        return pd.DataFrame()
    ts, code, act, side = x["ts"][keep], x["code"][keep], x["act"][keep], x["side"][keep]
    px, sz = x["px"][keep], x["sz"][keep]
    n = len(ts)
    minute = ts // 60_000_000_000
    seq = seq0 + np.arange(n)
    is_t = (act == T_) & np.isfinite(px)

    # reference price: last trade price of the same contract so far (carried across chunks)
    ref = np.full(n, np.nan)
    for c in np.unique(code):
        m = np.flatnonzero(code == c)
        tmask = is_t[m]
        pos = np.where(tmask, np.arange(len(m)), -1)
        last = np.maximum.accumulate(pos)
        vals = px[m]
        r = np.where(last >= 0, vals[np.maximum(last, 0)], state.get(names[c], np.nan))
        ref[m] = r
        if tmask.any():
            state[names[c]] = vals[np.flatnonzero(tmask)[-1]]

    key = minute * 1024 + code
    parts = []
    if is_t.any():
        tsz = sz[is_t]
        buy = np.where(side[is_t] == B_, tsz, 0.0)
        sell = np.where(side[is_t] == S_, tsz, 0.0)
        big = tsz >= large
        t = pd.DataFrame({"key": key[is_t], "px": px[is_t], "sz": tsz, "seq": seq[is_t], "buy": buy, "sell": sell,
                          "lbuy": np.where(big, buy, 0.0), "lsell": np.where(big, sell, 0.0)})
        g = t.groupby("key", sort=False)
        a = pd.DataFrame({"open": g["px"].first(), "high": g["px"].max(), "low": g["px"].min(),
                          "close": g["px"].last(), "volume": g["sz"].sum(), "ntrades": g["sz"].size(),
                          "buy": g["buy"].sum(), "sell": g["sell"].sum(), "lbuy": g["lbuy"].sum(),
                          "lsell": g["lsell"].sum(), "first_seq": g["seq"].min(), "last_seq": g["seq"].max()})
        parts.append(a)

    is_ac = ((act == A_) | (act == C_)) & np.isfinite(px) & np.isfinite(ref)
    if is_ac.any():
        dist = (px - ref) / TICK
        bid_near = (side == B_) & (dist <= 1) & (dist >= -near)
        ask_near = (side == S_) & (dist >= -1) & (dist <= near)
        add, cxl = act == A_, act == C_
        s_ = sz[is_ac]
        b = pd.DataFrame({"key": key[is_ac],
                          "bid_add": np.where((add & bid_near)[is_ac], s_, 0.0),
                          "bid_cxl": np.where((cxl & bid_near)[is_ac], s_, 0.0),
                          "ask_add": np.where((add & ask_near)[is_ac], s_, 0.0),
                          "ask_cxl": np.where((cxl & ask_near)[is_ac], s_, 0.0)})
        parts.append(b.groupby("key", sort=False).sum())
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, axis=1) if len(parts) > 1 else parts[0]
    out = out.reset_index()
    k = out.pop("key").to_numpy()
    out.insert(0, "minute", pd.to_datetime(k // 1024 * 60_000_000_000, utc=True))
    out.insert(1, "symbol", np.array(names, dtype=object)[k % 1024])
    return out


def combine(parts: list[pd.DataFrame]) -> pd.DataFrame:
    """Merge partial per-minute aggregates (a minute can straddle chunks/files)."""
    df = pd.concat([p for p in parts if len(p)], ignore_index=True)
    for c in SUMS:
        if c not in df:
            df[c] = 0.0
    for c in ["first_seq", "last_seq"]:
        if c not in df:
            df[c] = np.nan
    df[SUMS] = df[SUMS].fillna(0.0)
    keys = ["minute", "symbol"]
    sums = df.groupby(keys)[SUMS].sum()
    tr = df.dropna(subset=["open"]) if "open" in df else df.iloc[0:0]
    if len(tr):
        o = tr.sort_values("first_seq").groupby(keys)["open"].first()
        c = tr.sort_values("last_seq").groupby(keys)["close"].last()
        h = tr.groupby(keys)["high"].max()
        l = tr.groupby(keys)["low"].min()
        out = pd.concat([o, h, l, c, sums], axis=1)
    else:
        out = sums
    return out.reset_index().sort_values(keys).reset_index(drop=True)


def process_file(path, cache_dir, size, large, near):
    st = os.stat(path)
    key = hashlib.md5(f"{os.path.abspath(path)}|{st.st_size}|{st.st_mtime}|{large}|{near}".encode()).hexdigest()[:16]
    cpath = os.path.join(cache_dir, f"{os.path.basename(path)}.{key}.parquet")
    if os.path.exists(cpath):
        print(f"  cached: {os.path.basename(path)}")
        return pd.read_parquet(cpath)
    state, parts, seq, t0, rows = {}, [], 0, time.time(), 0
    for x, syms in arrays(path, size):
        parts.append(agg_chunk(x, syms.names, state, seq, large, near))
        seq += len(x["ts"])
        rows += len(x["ts"])
        el = time.time() - t0
        print(f"\r  {os.path.basename(path)}: {rows/1e6:,.0f}M records, {el/60:,.1f} min, {rows/max(el,1e-9)/1e6:,.1f}M/s",
              end="", flush=True)
    print()
    res = combine(parts) if parts else pd.DataFrame()
    # seq numbers are per-file; keep them file-ordered for cross-file merge
    if len(res):
        res["file_order"] = 0
    tmp = cpath + ".tmp"
    res.to_parquet(tmp, index=False)
    os.replace(tmp, cpath)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", help="folders or files with MBO data")
    ap.add_argument("--out", default="of_1m.parquet")
    ap.add_argument("--cache", default=".of_cache")
    ap.add_argument("--chunk", type=int, default=2_000_000, help="records per chunk (lower if memory is tight)")
    ap.add_argument("--large", type=int, default=20, help="lot size counted as a large trade")
    ap.add_argument("--near", type=int, default=5, help="ticks from last trade counted as near-book liquidity")
    ap.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)),
                    help="files processed in parallel (each uses ~0.5 GB RAM at the default chunk size)")
    ap.add_argument("--inspect", action="store_true")
    a = ap.parse_args()

    files = find_files(a.roots)
    mbo, total = [], 0
    print(f"Found {len(files)} candidate file(s):")
    for f in files:
        try:
            schema, s, e = describe(f)
        except Exception as ex:  # noqa: BLE001
            schema, s, e = f"unreadable ({ex.__class__.__name__})", None, None
        size = os.path.getsize(f)
        print(f"  {schema:12s} {size/1e9:8.2f} GB  {s.date() if s is not None else '?'} -> "
              f"{e.date() if e is not None else '?'}  {f}")
        if schema in ("mbo", "mbo?", "trades", "tbbo"):
            mbo.append((s if s is not None else pd.Timestamp.min.tz_localize("UTC"), f))
            total += size
    mbo.sort()
    print(f"Order-flow files (mbo/trades/tbbo): {len(mbo)}, {total/1e9:,.1f} GB")
    if a.inspect or not mbo:
        if not mbo:
            print("No MBO files found. Point this at the folder holding the MBO download.")
        if mbo:
            df = next(chunks(mbo[0][1], 200_000))
            print("\nfirst records of", mbo[0][1]); print(df.head(8).to_string())
            print("\nactions:", df["action"].value_counts().to_dict(), " sides:", df["side"].value_counts().to_dict())
            if "symbol" in df:
                print("symbols:", df["symbol"].value_counts().head(10).to_dict())
        return

    os.makedirs(a.cache, exist_ok=True)
    outs = []
    t0 = time.time()
    files_sorted = [f for _, f in mbo]
    if a.workers > 1 and len(files_sorted) > 1:
        from concurrent.futures import ProcessPoolExecutor
        print(f"Processing {len(files_sorted)} files with {a.workers} workers...")
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(process_file, files_sorted, [a.cache] * len(files_sorted),
                                  [a.chunk] * len(files_sorted), [a.large] * len(files_sorted),
                                  [a.near] * len(files_sorted)))
    else:
        results = []
        for i, f in enumerate(files_sorted):
            print(f"[{i+1}/{len(files_sorted)}] {f}")
            results.append(process_file(f, a.cache, a.chunk, a.large, a.near))
    for i, r in enumerate(results):
        if len(r):
            r["file_order"] = i
            outs.append(r)
    if not outs:
        sys.exit("No order-flow rows produced (no outright ES trades found).")
    allp = pd.concat(outs, ignore_index=True)
    # merge minutes split across files: order by file then within-file sequence
    allp["first_seq"] = allp["file_order"] * 1e15 + allp.get("first_seq", 0)
    allp["last_seq"] = allp["file_order"] * 1e15 + allp.get("last_seq", 0)
    res = combine([allp.drop(columns="file_order")])
    res = res.dropna(subset=["close"]) if "close" in res else res
    res.to_parquet(a.out, index=False)
    print(f"\nWrote {a.out}: {len(res):,} contract-minutes, {res['minute'].min()} -> {res['minute'].max()}, "
          f"contracts {sorted(res['symbol'].unique())}  ({(time.time()-t0)/60:,.1f} min)")


if __name__ == "__main__":
    main()
