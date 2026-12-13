"""Are 0DTE SPX options over- or under-priced? Compare what sellers collect with what options pay at expiry.

  python3 odte_calib.py /Users/you/ES_MBO/spx_options

For every day, entry time and out-of-the-money option (by side and delta bucket):
  delta      = the market's implied chance of finishing in the money (roughly)
  itm%       = how often it actually finished in the money
  bid / mid  = average premium a seller gets (bid) and the mid price, in $ per contract
  payout     = average amount the option paid at expiry, in $ per contract
  edge@bid   = (bid - payout) / bid: seller's margin after crossing the spread (before fees)
  days       = distinct days contributing (options on the same day are not independent)

Caution: every option on a day depends on that one day's SPX move, so with ~130 days these numbers mostly
reflect how calm or wild those months were. In a synthetic test with perfectly fair prices, a calm stretch
made 9:45 options look ~40% overpriced.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import odte_run as O  # noqa: E402

BUCKETS = [0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
ENTRIES = {"09:45": 585, "11:30": 690, "13:30": 810, "15:00": 900}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    a = ap.parse_args()
    q = O.load_quotes(O.find_cbbo(a.root))
    rows = []
    for d, g in q.groupby("day"):
        day = O.Day(g)
        if not np.isfinite(day.settle):
            continue
        for name, m in ENTRIES.items():
            st = O.entry_state(day, m)
            if st is None:
                continue
            r = st["r"]
            otm = np.where(day.call, day.K > st["S"], day.K < st["S"]) & np.isfinite(day.ask[r]) & (day.bid[r] > 0)
            for j in np.flatnonzero(otm):
                pay = max(day.settle - day.K[j], 0) if day.call[j] else max(day.K[j] - day.settle, 0)
                rows.append((d, name, "call" if day.call[j] else "put", abs(st["delta"][j]),
                             day.bid[r, j] * 100, day.mid[r, j] * 100, pay * 100, pay > 0,
                             (day.K[j] - st["S"]) / st["S"] * 100))
    df = pd.DataFrame(rows, columns=["day", "entry", "side", "delta", "bid", "mid", "payout", "itm", "dist%"])
    df["bucket"] = pd.cut(df["delta"], BUCKETS, include_lowest=True)
    g = df.groupby(["side", "entry", "bucket"], observed=True)
    out = g.agg(n=("delta", "size"), days=("day", "nunique"), delta=("delta", "mean"), itm=("itm", "mean"),
                bid=("bid", "mean"), mid=("mid", "mean"), payout=("payout", "mean"))
    out["itm%"] = (100 * out.pop("itm")).round(1)
    out["delta"] = (100 * out["delta"]).round(1)
    out["edge@bid"] = ((out["bid"] - out["payout"]) / out["bid"]).round(2)
    out[["bid", "mid", "payout"]] = out[["bid", "mid", "payout"]].round(1)
    pd.set_option("display.width", 200)
    print(f"{df.day.nunique()} days. delta and itm% in percent; $ per 1 contract.\n")
    print(out.to_string())
    os.makedirs("results_odte", exist_ok=True)
    out.to_csv("results_odte/calibration.csv")
    # where did the sold calls get hit?
    hits = df[(df.side == "call") & (df.entry == "13:30") & df.itm & (df.delta < 0.15)]
    print(f"\n13:30 calls under 15 delta that finished in the money: {hits.day.nunique()} distinct days "
          f"{sorted(map(str, hits.day.unique()))[:12]}")


if __name__ == "__main__":
    main()
