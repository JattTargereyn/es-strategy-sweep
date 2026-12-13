"""Library of price-chart strategies. Each returns signal[t] in {-1,0,1} using data up to close of bar t.

Each registry entry: (function, param_grid, kind)
  kind = "bar"      -> any timeframe (run on daily and intraday resamples)
  kind = "daily"    -> daily bars only
  kind = "intraday" -> RTH intraday bars, flat by the close each day
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

# ----------------------------------------------------------------- indicators

def sma(s, n): return s.rolling(n, min_periods=n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False, min_periods=n).mean()


def atr(df, n=14):
    pc = df.close.shift(1)
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def hold_state(long_entry, long_exit, short_entry=None, short_exit=None):
    """Turn entry/exit boolean events into a stateful position series."""
    n = len(long_entry)
    le, lx = long_entry.values, long_exit.values
    se = short_entry.values if short_entry is not None else np.zeros(n, bool)
    sx = short_exit.values if short_exit is not None else np.zeros(n, bool)
    pos = np.zeros(n)
    p = 0.0
    for i in range(n):
        if p == 1 and lx[i]: p = 0.0
        elif p == -1 and sx[i]: p = 0.0
        if p == 0:
            if le[i]: p = 1.0
            elif se[i]: p = -1.0
        pos[i] = p
    return pd.Series(pos, index=long_entry.index)


def time_stop(sig: pd.Series, bars: int) -> pd.Series:
    """Exit a position after `bars` bars if it has not exited already (re-entry needs a fresh signal)."""
    v = sig.values.copy()
    age = 0
    for i in range(len(v)):
        if v[i] != 0 and i and v[i - 1] == v[i]:
            age += 1
        else:
            age = 0
        if age >= bars:
            v[i] = 0
    return pd.Series(v, index=sig.index)


def side(sig, mode):
    if mode == "long":
        return sig.clip(lower=0)
    if mode == "short":
        return sig.clip(upper=0)
    return sig


def flat_eod(sig: pd.Series) -> pd.Series:
    """Zero the signal on the last two bars of each date so the position exits at the open of the final bar."""
    d = pd.Series(sig.index.date, index=sig.index)
    last = d != d.shift(-1)
    penult = d != d.shift(-2)
    return sig.where(~(last | penult), 0.0)

# ----------------------------------------------------------------- trend following

def ma_cross(df, fast, slow, mode="both"):
    if fast >= slow: return None
    s = np.sign(sma(df.close, fast) - sma(df.close, slow)).fillna(0)
    return side(s, mode)


def ema_cross(df, fast, slow, mode="both"):
    if fast >= slow: return None
    s = np.sign(ema(df.close, fast) - ema(df.close, slow)).fillna(0)
    return side(s, mode)


def price_vs_ma(df, n, mode="long"):
    return side(np.sign(df.close - sma(df.close, n)).fillna(0), mode)


def donchian(df, entry, exit_, mode="both"):
    if exit_ >= entry: return None
    hh = df.high.rolling(entry).max().shift(1)
    ll = df.low.rolling(entry).min().shift(1)
    xh = df.high.rolling(exit_).max().shift(1)
    xl = df.low.rolling(exit_).min().shift(1)
    s = hold_state(df.close > hh, df.close < xl, df.close < ll, df.close > xh)
    return side(s, mode)


def bollinger_breakout(df, n, k, mode="both"):
    m, sd = sma(df.close, n), df.close.rolling(n).std()
    s = hold_state(df.close > m + k * sd, df.close < m, df.close < m - k * sd, df.close > m)
    return side(s, mode)


def keltner_breakout(df, n, k, mode="both"):
    m, a = ema(df.close, n), atr(df, n)
    s = hold_state(df.close > m + k * a, df.close < m, df.close < m - k * a, df.close > m)
    return side(s, mode)


def macd(df, fast, slow, sig, mode="both"):
    if fast >= slow: return None
    line = ema(df.close, fast) - ema(df.close, slow)
    return side(np.sign(line - ema(line, sig)).fillna(0), mode)


def roc_momentum(df, n, mode="both"):
    return side(np.sign(df.close.pct_change(n)).fillna(0), mode)


def supertrend(df, n, mult, mode="both"):
    a = atr(df, n).values
    hl2 = ((df.high + df.low) / 2).values
    c = df.close.values
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fu, fl = ub.copy(), lb.copy()
    trend = np.zeros(len(c))
    t = 1
    for i in range(1, len(c)):
        if np.isnan(a[i]):
            continue
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1] or np.isnan(fu[i - 1])) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1] or np.isnan(fl[i - 1])) else fl[i - 1]
        if t == 1 and c[i] < fl[i]: t = -1
        elif t == -1 and c[i] > fu[i]: t = 1
        trend[i] = t
    return side(pd.Series(trend, index=df.index), mode)


def ichimoku(df, tenkan=9, kijun=26, mode="both"):
    mid = lambda n: (df.high.rolling(n).max() + df.low.rolling(n).min()) / 2
    t, k = mid(tenkan), mid(kijun)
    span_a = ((t + k) / 2).shift(kijun)
    span_b = mid(2 * kijun).shift(kijun)
    top, bot = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    s = pd.Series(np.where((df.close > top) & (t > k), 1, np.where((df.close < bot) & (t < k), -1, 0)), index=df.index)
    return side(s, mode)


def heikin_ashi(df, confirm, mode="both"):
    hac = (df.open + df.high + df.low + df.close) / 4
    v, cv = hac.to_numpy(copy=True), hac.to_numpy()
    v[0] = (df.open.iloc[0] + df.close.iloc[0]) / 2
    for i in range(1, len(v)):
        v[i] = (v[i - 1] + cv[i - 1]) / 2
    up = (hac > pd.Series(v, index=df.index)).astype(int)
    green = up.rolling(confirm).sum() == confirm
    red = (1 - up).rolling(confirm).sum() == confirm
    s = hold_state(green, red, red, green)
    return side(s, mode)


def psar(df, step=0.02, max_step=0.2, mode="both"):
    h, l = df.high.values, df.low.values
    n = len(h)
    trend, af, ep, sar = 1, step, h[0], l[0]
    out = np.zeros(n)
    for i in range(1, n):
        sar = sar + af * (ep - sar)
        if trend == 1:
            sar = min(sar, l[i - 1], l[i - 2] if i > 1 else l[i - 1])
            if l[i] < sar:
                trend, sar, ep, af = -1, ep, l[i], step
            elif h[i] > ep:
                ep, af = h[i], min(af + step, max_step)
        else:
            sar = max(sar, h[i - 1], h[i - 2] if i > 1 else h[i - 1])
            if h[i] > sar:
                trend, sar, ep, af = 1, ep, h[i], step
            elif l[i] < ep:
                ep, af = l[i], min(af + step, max_step)
        out[i] = trend
    return side(pd.Series(out, index=df.index), mode)

# ----------------------------------------------------------------- mean reversion

def rsi_reversion(df, n, lo, hold, trend_ma=0, mode="both"):
    r = rsi(df.close, n)
    hi = 100 - lo
    up = df.close > sma(df.close, trend_ma) if trend_ma else pd.Series(True, index=df.index)
    s = hold_state((r < lo) & up, r > 50, (r > hi) & ~up if trend_ma else (r > hi), r < 50)
    return side(time_stop(s, hold), mode)


def bollinger_reversion(df, n, k, hold, mode="both"):
    m, sd = sma(df.close, n), df.close.rolling(n).std()
    s = hold_state(df.close < m - k * sd, df.close > m, df.close > m + k * sd, df.close < m)
    return side(time_stop(s, hold), mode)


def ibs(df, lo, hold, trend_ma=0, mode="long"):
    """Internal bar strength: close near the low of the bar -> buy; near the high -> sell."""
    v = (df.close - df.low) / (df.high - df.low).replace(0, np.nan)
    up = df.close > sma(df.close, trend_ma) if trend_ma else pd.Series(True, index=df.index)
    s = hold_state((v < lo) & up, v > 1 - lo, (v > 1 - lo) & ~up if trend_ma else (v > 1 - lo), v < lo)
    return side(time_stop(s, hold), mode)


def down_streak(df, n, hold, mode="long"):
    d = np.sign(df.close.diff())
    dn = (d < 0).astype(int).rolling(n).sum() == n
    upn = (d > 0).astype(int).rolling(n).sum() == n
    s = hold_state(dn, df.close > df.high.shift(1), upn, df.close < df.low.shift(1))
    return side(time_stop(s, hold), mode)


def williams_r(df, n, lo, hold, mode="both"):
    hh, ll = df.high.rolling(n).max(), df.low.rolling(n).min()
    wr = -100 * (hh - df.close) / (hh - ll).replace(0, np.nan)
    s = hold_state(wr < -100 + lo, wr > -50, wr > -lo, wr < -50)
    return side(time_stop(s, hold), mode)


def stochastic(df, n, d, lo, hold, mode="both"):
    hh, ll = df.high.rolling(n).max(), df.low.rolling(n).min()
    k = 100 * (df.close - ll) / (hh - ll).replace(0, np.nan)
    ds = k.rolling(d).mean()
    s = hold_state((ds < lo) & (k > ds), ds > 50, (ds > 100 - lo) & (k < ds), ds < 50)
    return side(time_stop(s, hold), mode)


def zscore_reversion(df, n, z, hold, mode="both"):
    zs = (df.close - sma(df.close, n)) / df.close.rolling(n).std()
    s = hold_state(zs < -z, zs > 0, zs > z, zs < 0)
    return side(time_stop(s, hold), mode)

# ----------------------------------------------------------------- bar patterns (daily)

def inside_bar_breakout(df, hold, mode="both"):
    inside = (df.high < df.high.shift(1)) & (df.low > df.low.shift(1))
    ref_h, ref_l = df.high.where(inside).ffill(), df.low.where(inside).ffill()
    armed = inside.shift(1).fillna(False).astype(bool)
    s = hold_state(armed & (df.close > ref_h.shift(1)), pd.Series(False, index=df.index),
                   armed & (df.close < ref_l.shift(1)), pd.Series(False, index=df.index))
    return side(time_stop(s, hold), mode)


def nr7(df, n, hold, mode="both"):
    rng = df.high - df.low
    narrow = rng == rng.rolling(n).min()
    armed = narrow.shift(1).fillna(False).astype(bool)
    s = hold_state(armed & (df.close > df.high.shift(1)), pd.Series(False, index=df.index),
                   armed & (df.close < df.low.shift(1)), pd.Series(False, index=df.index))
    return side(time_stop(s, hold), mode)


def engulfing(df, hold, mode="both"):
    o, c = df.open, df.close
    bull = (c > o) & (c.shift(1) < o.shift(1)) & (c > o.shift(1)) & (o < c.shift(1))
    bear = (c < o) & (c.shift(1) > o.shift(1)) & (c < o.shift(1)) & (o > c.shift(1))
    s = hold_state(bull, bear, bear, bull)
    return side(time_stop(s, hold), mode)


def turn_of_month(df, before, after):
    """Long the last `before` trading days of a month through the first `after` of the next."""
    idx = df.index
    month = pd.Series(idx.month, index=idx)
    rank_end = month.groupby((month != month.shift()).cumsum()).cumcount(ascending=False)
    rank_start = month.groupby((month != month.shift()).cumsum()).cumcount()
    # signal decided at close t for bar t+1: hold during t+1 if t+1 is in the window
    in_win = (rank_end < before) | (rank_start < after)
    return in_win.shift(-1).fillna(False).astype(float)


def day_of_week(df, dow):
    """Long only on a given weekday (0=Mon). Calendar effect baseline."""
    return pd.Series((df.index.dayofweek == dow).astype(float), index=df.index).shift(-1).fillna(0)

# ----------------------------------------------------------------- intraday (RTH bars)

def _day(df):
    return pd.Series(df.index.date, index=df.index)


def orb(df, minutes, target_r, mode="both"):
    """Opening range breakout: range of the first `minutes`; stop at the other side; optional R target."""
    day = _day(df)
    t = df.index.hour * 60 + df.index.minute - (9 * 60 + 30)
    in_or = pd.Series(t < minutes, index=df.index)
    orh = df.high.where(in_or).groupby(day).transform("max")
    orl = df.low.where(in_or).groupby(day).transform("min")
    after = ~in_or
    c = df.close.values
    out = np.zeros(len(df))
    dvals = day.values
    p, traded, entry, stop, tgt = 0.0, False, 0.0, 0.0, 0.0
    for i in range(len(df)):
        if i == 0 or dvals[i] != dvals[i - 1]:
            p, traded = 0.0, False
        if after.iat[i]:
            h, l = orh.iat[i], orl.iat[i]
            r = h - l
            if p == 1 and (c[i] < stop or (target_r and c[i] >= tgt)): p = 0.0
            elif p == -1 and (c[i] > stop or (target_r and c[i] <= tgt)): p = 0.0
            if p == 0 and not traded and r > 0:
                if c[i] > h:
                    p, traded, stop, tgt = 1.0, True, l, c[i] + target_r * r
                elif c[i] < l:
                    p, traded, stop, tgt = -1.0, True, h, c[i] - target_r * r
        out[i] = p
    return side(flat_eod(pd.Series(out, index=df.index)), mode)


def vwap_reversion(df, k, mode="both"):
    day = _day(df)
    tp = (df.high + df.low + df.close) / 3
    vol = df.volume.replace(0, 1.0)
    vwap = (tp * vol).groupby(day).cumsum() / vol.groupby(day).cumsum()
    dev = (df.close - vwap) / atr(df, 20)
    s = hold_state(dev < -k, dev > 0, dev > k, dev < 0)
    return side(flat_eod(s), mode)


def vwap_trend(df, confirm, mode="both"):
    day = _day(df)
    tp = (df.high + df.low + df.close) / 3
    vol = df.volume.replace(0, 1.0)
    vwap = (tp * vol).groupby(day).cumsum() / vol.groupby(day).cumsum()
    above = (df.close > vwap).astype(int)
    up = above.rolling(confirm).sum() == confirm
    dn = (1 - above).rolling(confirm).sum() == confirm
    s = hold_state(up, dn, dn, up)
    return side(flat_eod(s), mode)


def prev_day_breakout(df, mode="both"):
    """Break of the prior RTH day's high/low; exit at the close."""
    day = _day(df)
    dh = df.high.groupby(day).max().shift(1)
    dl = df.low.groupby(day).min().shift(1)
    ph, pl = day.map(dh), day.map(dl)
    s = hold_state(df.close > ph, df.close < pl, df.close < pl, df.close > ph)
    return side(flat_eod(s), mode)


def gap_fade_intraday(df, min_gap_pct, mode="both"):
    """At the first RTH bar's close, fade the overnight gap (vs prior RTH close) until it fills or the day ends."""
    day = _day(df)
    first = day != day.shift(1)
    prev_close = df.close.groupby(day).last().shift(1)
    pc = day.map(prev_close)
    gap = (df.open.where(first).groupby(day).transform("first") - pc) / pc * 100
    out = np.zeros(len(df))
    c, dvals = df.close.values, day.values
    p = 0.0
    for i in range(len(df)):
        if first.iat[i]:
            p = 0.0
            g = gap.iat[i]
            if not np.isnan(g) and abs(g) >= min_gap_pct:
                p = -np.sign(g)
        elif p == 1 and c[i] >= pc.iat[i]: p = 0.0
        elif p == -1 and c[i] <= pc.iat[i]: p = 0.0
        out[i] = p
    return side(flat_eod(pd.Series(out, index=df.index)), mode)


def first_hour_momentum(df, minutes, mode="both"):
    """If the first `minutes` of RTH are up (down), hold long (short) to the close."""
    day = _day(df)
    at = pd.Series(df.index.hour * 60 + df.index.minute - (9 * 60 + 30), index=df.index)
    open_ = df.open.groupby(day).transform("first")
    new_day = day != day.shift(1)
    is_trig = (at >= minutes - 5) & ((at.shift(1) < minutes - 5) | new_day) & (at >= minutes - 5)
    d = np.sign(df.close - open_).where(is_trig)
    s = d.groupby(day).ffill().fillna(0)
    return side(flat_eod(s), mode)


def last_hour_momentum(df, mode="long"):
    """Intraday momentum: sign of (open -> 15:00) return, held 15:00 -> close."""
    day = _day(df)
    open_ = df.open.groupby(day).transform("first")
    t = df.index.hour * 60 + df.index.minute
    at = pd.Series(t, index=df.index)
    is_trig = (at >= 15 * 60) & (at.shift(1) < 15 * 60) & (day == day.shift(1))
    d = np.sign(df.close - open_).where(is_trig)
    s = d.groupby(day).ffill().fillna(0)
    return side(flat_eod(s), mode)

# ----------------------------------------------------------------- registry

M3 = ["both", "long", "short"]
REGISTRY = {
    # trend
    "ma_cross": (ma_cross, dict(fast=[5, 10, 20, 50], slow=[20, 50, 100, 200], mode=M3), "bar"),
    "ema_cross": (ema_cross, dict(fast=[8, 12, 20], slow=[26, 50, 100], mode=M3), "bar"),
    "price_vs_ma": (price_vs_ma, dict(n=[20, 50, 100, 200], mode=M3), "bar"),
    "donchian": (donchian, dict(entry=[20, 55, 100], exit_=[10, 20, 50], mode=M3), "bar"),
    "bollinger_breakout": (bollinger_breakout, dict(n=[20, 50], k=[1.5, 2.0, 2.5], mode=M3), "bar"),
    "keltner_breakout": (keltner_breakout, dict(n=[20, 50], k=[1.0, 1.5, 2.0], mode=M3), "bar"),
    "macd": (macd, dict(fast=[12], slow=[26], sig=[9], mode=M3), "bar"),
    "roc_momentum": (roc_momentum, dict(n=[10, 20, 60, 120], mode=M3), "bar"),
    "supertrend": (supertrend, dict(n=[10, 20], mult=[2.0, 3.0, 4.0], mode=M3), "bar"),
    "ichimoku": (ichimoku, dict(tenkan=[9], kijun=[26], mode=M3), "bar"),
    "heikin_ashi": (heikin_ashi, dict(confirm=[1, 2, 3], mode=M3), "bar"),
    "psar": (psar, dict(step=[0.01, 0.02], max_step=[0.2], mode=M3), "bar"),
    # mean reversion
    "rsi_reversion": (rsi_reversion, dict(n=[2, 3, 5, 14], lo=[5, 10, 20, 30], hold=[3, 5, 10], trend_ma=[0, 200], mode=M3), "bar"),
    "bollinger_reversion": (bollinger_reversion, dict(n=[10, 20], k=[1.5, 2.0, 2.5], hold=[3, 5, 10], mode=M3), "bar"),
    "ibs": (ibs, dict(lo=[0.1, 0.2, 0.3], hold=[1, 3, 5], trend_ma=[0, 200], mode=M3), "bar"),
    "down_streak": (down_streak, dict(n=[1, 2, 3, 4], hold=[3, 5], mode=M3), "bar"),
    "williams_r": (williams_r, dict(n=[2, 5, 10], lo=[5, 10, 20], hold=[3, 5], mode=M3), "bar"),
    "stochastic": (stochastic, dict(n=[5, 14], d=[3], lo=[10, 20], hold=[3, 5, 10], mode=M3), "bar"),
    "zscore_reversion": (zscore_reversion, dict(n=[10, 20, 50], z=[1.5, 2.0, 2.5], hold=[3, 5, 10], mode=M3), "bar"),
    # patterns
    "inside_bar_breakout": (inside_bar_breakout, dict(hold=[1, 3, 5], mode=M3), "bar"),
    "nr7": (nr7, dict(n=[4, 7], hold=[1, 3, 5], mode=M3), "bar"),
    "engulfing": (engulfing, dict(hold=[1, 3, 5], mode=M3), "bar"),
    # calendar (daily)
    "turn_of_month": (turn_of_month, dict(before=[1, 2, 3], after=[1, 2, 3, 4]), "daily"),
    "day_of_week": (day_of_week, dict(dow=[0, 1, 2, 3, 4]), "daily"),
    # intraday RTH
    "orb": (orb, dict(minutes=[5, 15, 30, 60], target_r=[0, 1.0, 2.0], mode=M3), "intraday"),
    "vwap_reversion": (vwap_reversion, dict(k=[1.0, 2.0, 3.0], mode=M3), "intraday"),
    "vwap_trend": (vwap_trend, dict(confirm=[1, 3, 6], mode=M3), "intraday"),
    "prev_day_breakout": (prev_day_breakout, dict(mode=M3), "intraday"),
    "gap_fade_intraday": (gap_fade_intraday, dict(min_gap_pct=[0.1, 0.25, 0.5], mode=M3), "intraday"),
    "first_hour_momentum": (first_hour_momentum, dict(minutes=[30, 60], mode=M3), "intraday"),
    "last_hour_momentum": (last_hour_momentum, dict(mode=M3), "intraday"),
}


def grid(params: dict):
    keys = list(params)
    for vals in itertools.product(*(params[k] for k in keys)):
        yield dict(zip(keys, vals))
