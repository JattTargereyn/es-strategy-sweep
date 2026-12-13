"""Vectorized next-bar-open execution engine with costs, plus performance statistics.

Convention: a strategy returns `signal[t]` in {-1, 0, +1}, decided using information up to
and including the CLOSE of bar t. The position is entered at the OPEN of bar t+1. No lookahead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

POINT_VALUE = 50.0      # ES: $50 per index point (use 5.0 for MES)
TICK = 0.25
COMMISSION_SIDE = 2.25  # $ per contract per side (broker + exchange, roughly)
SLIPPAGE_TICKS = 1.0    # ticks of slippage per side


def cost_per_side(point_value=POINT_VALUE, slip_ticks=SLIPPAGE_TICKS, comm=COMMISSION_SIDE):
    return slip_ticks * TICK * point_value + comm


def run(df: pd.DataFrame, signal: pd.Series, point_value=POINT_VALUE,
        slip_ticks=SLIPPAGE_TICKS, comm=COMMISSION_SIDE) -> pd.DataFrame:
    sig = signal.reindex(df.index).fillna(0.0).clip(-1, 1)
    held = sig.shift(1).fillna(0.0)               # position during bar t (entered at open t)
    prev_held = held.shift(1).fillna(0.0)
    o, c = df["open"], df["close"]
    pc = c.shift(1)
    gap_pnl = (prev_held * (o - pc)).fillna(0.0)   # overnight/inter-bar gap belongs to the old position
    bar_pnl = held * (c - o)
    turnover = (held - prev_held).abs()
    costs = turnover * cost_per_side(point_value, slip_ticks, comm)
    pnl = (gap_pnl + bar_pnl) * point_value - costs
    return pd.DataFrame({"pos": held, "pnl": pnl, "turnover": turnover})


def trades(res: pd.DataFrame) -> pd.Series:
    """P&L per round-trip trade (a position flip closes one trade and opens another)."""
    pos = res["pos"].values
    pnl = res["pnl"].values
    out, cur, open_ = [], 0.0, False
    for i in range(len(pos)):
        prev = pos[i - 1] if i else 0.0
        if open_ and pos[i] != prev:
            # the cost of closing is charged on bar i; split: attribute bar i's pnl to new state
            out.append(cur)
            cur, open_ = 0.0, False
        if pos[i] != 0:
            open_ = True
        cur += pnl[i]
    if open_:
        out.append(cur)
    return pd.Series(out, dtype=float)


def stats(res: pd.DataFrame, label: str = "") -> dict:
    daily = res["pnl"].groupby(res.index.date).sum()
    daily = daily[daily.index.map(lambda d: pd.Timestamp(d).dayofweek < 5)]
    tr = trades(res)
    eq = res["pnl"].cumsum()
    dd = (eq - eq.cummax()).min()
    sd = daily.std()
    sharpe = daily.mean() / sd * np.sqrt(252) if sd > 0 else 0.0
    gross_win = tr[tr > 0].sum()
    gross_loss = -tr[tr < 0].sum()
    years = max((res.index[-1] - res.index[0]).days / 365.25, 1e-9)
    return {
        "label": label,
        "net_$": round(eq.iloc[-1], 0),
        "$/yr": round(eq.iloc[-1] / years, 0),
        "sharpe": round(sharpe, 2),
        "trades": int(len(tr)),
        "win%": round(100 * (tr > 0).mean(), 1) if len(tr) else 0.0,
        "pf": round(gross_win / gross_loss, 2) if gross_loss > 0 else np.inf,
        "avg_trade_$": round(tr.mean(), 1) if len(tr) else 0.0,
        "max_dd_$": round(dd, 0),
        "exposure%": round(100 * (res["pos"] != 0).mean(), 1),
    }


def alpha_daily(res: pd.DataFrame, mkt: pd.DataFrame) -> tuple[pd.Series, float]:
    """Daily P&L with market exposure removed: pnl - beta * (1-contract buy&hold pnl). Returns (residual, beta)."""
    s = res["pnl"].groupby(res.index.date).sum()
    m = mkt["pnl"].groupby(mkt.index.date).sum().reindex(s.index).fillna(0.0)
    var = m.var()
    beta = float(((s - s.mean()) * (m - m.mean())).mean() / var) if var > 0 else 0.0
    beta = max(beta, 0.0) if s.std() > 0 else 0.0  # only strip positive exposure (long bias)
    return s - beta * m, beta


def bootstrap_pvalue(res, n=2000, seed=0, daily=None) -> float:
    """P(mean daily pnl <= 0) under a circular block bootstrap of daily P&L (block length 5 days)."""
    if daily is None:
        daily = res["pnl"].groupby(res.index.date).sum()
    daily = np.asarray(daily, dtype=float)
    if len(daily) < 20 or daily.std() == 0:
        return 1.0
    rng = np.random.default_rng(seed)
    T, block = len(daily), 5
    means = np.empty(n)
    centered = daily - daily.mean()
    for k in range(n):
        idx = []
        while len(idx) < T:
            s = rng.integers(T)
            idx.extend(range(s, s + block))
        idx = np.array(idx[:T]) % T
        means[k] = centered[idx].mean()
    return float((means >= daily.mean()).mean())
