# ES chart-strategy sweep

Runs ~30 price-chart strategy families (≈2,600 parameter/timeframe combinations) on ES data and
separates real edge from curve-fitting.

## Run

```bash
pip install pandas numpy tabulate
python3 run_all.py /path/to/es_data.csv --tz America/Chicago
```

- `--tz`: timezone of the file's timestamps if they carry none (default UTC). Getting this wrong breaks
  the RTH / opening-range strategies, so check it.
- `--mes`: size results as MES ($5/pt) instead of ES ($50/pt).
- `--only orb,ibs`: run a subset.
- Accepts CSV or Parquet with any common column names (datetime or date+time, open/high/low/close/volume,
  epoch timestamps too). 1-minute data or finer enables every timeframe; daily data runs daily strategies only.
- Data should be back-adjusted continuous (or at least roll-gap-free); raw front-month splices create
  fake gaps at each roll that some strategies will "trade".

## Preparing Databento / per-contract data

If your bars are per-contract (e.g. Databento `ohlcv-1m` with several `symbol`s, spreads, DBN files),
build one back-adjusted front-month series first (input is only read; output is gitignored):

```bash
python3 prepare_es.py /path/to/es_1m --inspect          # describe files, columns, symbols
python3 prepare_es.py /path/to/es_1m --out es_1m_continuous.csv
python3 run_all.py es_1m_continuous.csv --tz UTC --out results
```

It drops spreads, rolls on prior-session volume, Panama back-adjusts at each roll, writes UTC timestamps,
and prints sanity checks (bars/session, price range, largest 1-minute moves, each roll's gap).
DBN input needs `pip install databento`.

## What it tests

| Group | Strategies | Timeframes |
|---|---|---|
| Trend | SMA/EMA cross, price vs MA, Donchian/Turtle, Bollinger & Keltner breakout, MACD, ROC momentum, Supertrend, Ichimoku, Heikin-Ashi, Parabolic SAR | 1D, 60m, 15m |
| Mean reversion | RSI (incl. RSI-2), Bollinger reversion, IBS, down-streaks, Williams %R, stochastic, z-score | 1D, 60m, 15m |
| Bar patterns | inside-bar breakout, NR4/NR7, engulfing | 1D, 60m, 15m |
| Calendar | turn-of-month, day-of-week | 1D |
| Intraday (RTH, flat by close) | opening-range breakout (5–60 min, R targets), VWAP reversion, VWAP trend, prior-day high/low breakout, gap fade, first-hour and last-hour momentum | 5m RTH |

Every strategy is run long-only, short-only and both directions.

## How it avoids fooling you

- **No lookahead:** signals use data through bar *t*'s close and fill at bar *t+1*'s open.
- **Costs:** 1 tick slippage + $2.25 commission per side (≈ $29.50 per ES round trip).
- **Walk-forward (primary test):** re-pick parameters every 3 months using only past data, trade the next 3 months.
  This yields ~18 months of genuinely out-of-sample P&L.
- **Market exposure removed:** a long-biased system in a rising market looks great; P&L explained by beta to
  buy-and-hold is stripped before testing significance.
- **Block-bootstrap p-values** on daily P&L, plus a **Bonferroni correction** for the number of families tested.
- **Parameter robustness:** share of each family's parameter sets that are profitable out-of-sample.

Validated on synthetic random walks (zero, up and down drift): 0 "confirmed" strategies in 4/4 runs.

## Read this before trusting any result

With 2 years of data, the standard error of a Sharpe ratio is about ±0.7. A planted edge with a true Sharpe of ~1.3
measured 0.35 over 2 years in testing. So:

- "Confirmed" means a large, consistent effect. Expect few or none.
- "Candidates" include roughly 1 in 20 families by pure luck. Treat them as hypotheses.
- To raise confidence: test candidates on more history (ES back to 2010+), and on NQ / YM / RTY with the same
  parameters (`run_all.py nq.csv --only <strategy>`). A real effect should show up on related markets.

## Outputs (`results/`)

`report.md` (start here), `walk_forward.csv`, `wf_confirmed.csv`, `wf_candidates.csv`,
`walk_forward_daily_pnl.csv`, `summary.csv` (single 60/40 split), `all_runs.csv` (every combination).

## Order-flow strategies from Databento MBO data

```bash
pip install databento pyarrow
python3 of_run.py /path/to/ES_MBO            # builds of_1m.parquet from every MBO file found, then runs
python3 of_build.py /path/to/ES_MBO --inspect # just list the files found and show sample records
```

`of_build.py` streams every MBO file (`*.dbn` / `*.dbn.zst`, any folder depth) in 2M-record chunks, keeps
outright ES contracts only (spreads dropped), skips book-snapshot records, and writes one row per
contract-minute: trade OHLC and volume, aggressive buy/sell volume, large-print (>= 20 lots) buy/sell volume,
and resting-order adds/cancels within 5 ticks of the last trade on each side. Each file's result is cached in
`.of_cache/`, so an interrupted run picks up where it stopped. Input files are only read.

`of_run.py` trades the front contract (previous session's volume leader) during regular hours, flat by the
close, on 1/5/15-minute bars, and judges every family by walk-forward with the same costs and statistics as
`run_all.py`:

| Strategy | Idea |
|---|---|
| delta_momentum | strong net aggressive buying/selling -> go with it |
| delta_fade | extreme aggression -> exhaustion, trade against it |
| divergence | new low with positive delta (or new high with negative delta) -> reversal |
| absorption | heavy aggression that fails to move price -> trade with the passive side |
| liquidity | net resting bids vs asks being added near price -> follow |
| big_trades | net aggressive volume from large prints -> follow |
| flow_trend | cumulative delta above its average and price above VWAP -> long (mirror short) |
| open_delta | net delta in the first 15/30/60 minutes -> hold that direction to the close |

Tested on synthetic MBO: a planted flow-predicts-price effect was found in the right families
(momentum / large prints / flow trend, with fades losing), and two no-edge datasets gave 0 confirmed, 0 candidates.

## 0DTE SPX options (Databento cbbo-1m)

```bash
python3 odte_run.py /path/to/spx_options
```

Finds every cbbo-1m file, keeps same-day-expiry SPXW options, derives the SPX level from put-call parity,
and backtests iron condors, put/call credit spreads, iron flies and long straddles at 7 entry times, several
deltas, wing widths and stop levels. Fills at the real bid/ask, $1/contract/side, cash settlement at the
close. Judged by monthly walk-forward with bootstrap p-values, plus worst-day and CVaR tail stats.
Validated on synthetic quotes: overpriced options -> seller strategies confirmed; fairly priced -> nothing.
