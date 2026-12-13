"""Load ES OHLCV data from CSV/Parquet with automatic column detection, and resample."""
from __future__ import annotations

import pandas as pd

ALIASES = {
    "open": ["open", "o", "open_price", "first"],
    "high": ["high", "h", "high_price", "max"],
    "low": ["low", "l", "low_price", "min"],
    "close": ["close", "c", "last", "close_price", "settle", "price"],
    "volume": ["volume", "vol", "v", "totalvolume", "total_volume"],
}
DT_NAMES = ["datetime", "timestamp", "ts_event", "time", "date_time", "ts", "date"]


def _find(cols, names):
    low = {c.lower().strip().replace(" ", "_"): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def load(path: str, tz: str | None = None, session_tz: str = "America/New_York") -> pd.DataFrame:
    """Return a DataFrame indexed by tz-aware timestamps (in session_tz) with open/high/low/close/volume.

    tz: timezone the raw timestamps are in, when they carry none (e.g. 'UTC', 'America/Chicago').
    """
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
    else:
        df = pd.read_csv(path, sep=None, engine="python")

    cols = list(df.columns)
    d = _find(cols, ["date"])
    t = _find(cols, ["time"])
    if d is not None and t is not None and d != t:
        ts = pd.to_datetime(df[d].astype(str) + " " + df[t].astype(str))
    else:
        dt_col = _find(cols, DT_NAMES)
        if dt_col is None:
            raise ValueError(f"No datetime column found in {cols}")
        s = df[dt_col]
        if pd.api.types.is_numeric_dtype(s):  # epoch: guess unit from magnitude
            unit = "ns" if s.iloc[0] > 1e17 else "ms" if s.iloc[0] > 1e11 else "s"
            ts = pd.to_datetime(s, unit=unit, utc=True)
        else:
            ts = pd.to_datetime(s, utc=False, format="mixed")

    out = pd.DataFrame(index=pd.DatetimeIndex(ts))
    for k, names in ALIASES.items():
        c = _find(cols, names)
        if c is None:
            if k == "volume":
                out[k] = 0.0
                continue
            raise ValueError(f"Column for '{k}' not found in {cols}")
        out[k] = pd.to_numeric(df[c], errors="coerce").values

    idx = out.index
    if idx.tz is None:
        idx = idx.tz_localize(tz or "UTC", ambiguous="NaT", nonexistent="NaT")
    out.index = idx.tz_convert(session_tz)
    out = out[out.index.notna()].dropna(subset=["open", "high", "low", "close"])
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out = out[(out.high >= out.low) & (out.close > 0)]
    return out


def bar_minutes(df: pd.DataFrame) -> float:
    return df.index.to_series().diff().dt.total_seconds().median() / 60.0


def resample(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample intraday bars. rule like '15min', '60min', or '1D' (daily bars use the 6pm ET session roll)."""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    if rule.upper() in ("1D", "D"):
        # CME Globex session runs 18:00 ET -> 17:00 ET; shift so each session lands on its trade date.
        shifted = df.copy()
        shifted.index = shifted.index + pd.Timedelta(hours=6)
        out = shifted.resample("1D").agg(agg).dropna(subset=["open"])
        out = out[out.index.dayofweek < 5]
        return out
    return df.resample(rule, label="left", closed="left").agg(agg).dropna(subset=["open"])


def rth(df: pd.DataFrame) -> pd.DataFrame:
    """Regular trading hours 09:30-16:00 ET (index must already be in America/New_York)."""
    return df.between_time("09:30", "15:59")
