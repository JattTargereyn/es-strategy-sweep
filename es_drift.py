"""Average ES move in each intraday segment (RTH, ET), overall and by quarter.  python3 es_drift.py es_1m_continuous.csv"""
import sys, numpy as np, pandas as pd
import data
df = data.rth(data.load(sys.argv[1], tz="UTC"))
day = pd.Series(df.index.date, index=df.index)
def px(hhmm):  # open price of the bar starting at hh:mm each day
    s = df["open"][df.index.strftime("%H:%M") == hhmm]
    return pd.Series(s.values, index=s.index.date)
close = df["close"].groupby(day).last()
segs = {"09:45->11:30": (px("09:45"), px("11:30")), "11:30->13:30": (px("11:30"), px("13:30")),
        "13:30->close": (px("13:30"), close), "15:00->close": (px("15:00"), close)}
rows = []
for name, (a, b) in segs.items():
    r = ((b / a - 1) * 100).dropna()
    for per, g in r.groupby(pd.Series(pd.to_datetime(r.index)).dt.to_period("Q").astype(str).values):
        rows.append((name, per, len(g), g.mean(), (g > 0).mean() * 100))
    t = r.mean() / r.std() * np.sqrt(len(r))
    rows.append((name, "ALL", len(r), r.mean(), (r > 0).mean() * 100))
    print(f"{name}: avg {r.mean():+.3f}%  up {100*(r>0).mean():.0f}% of {len(r)} days  t={t:+.2f}")
out = pd.DataFrame(rows, columns=["segment", "quarter", "days", "avg_%", "up_%"]).round(3)
print(); print(out.pivot(index="quarter", columns="segment", values="avg_%").to_string())
