# qm_pdf_trader_VIX

Fork of [qm_pdf_trader](../qm_pdf_trader/) that applies the same QM-PDF
two-head methodology to the **S&P 500 / VIX** pair instead of **BTC / DVOL**.

The model code, losses, encoder, two-head architecture, and training loop
are reused unchanged. Only the data ingest, PDF construction (window
cadence + grid), and the gradient-trading scripts have been rewritten for
the daily-cadence equity-vol problem.

## Methodology recap

The original BTC project found that the model's predicted vol from the
shape head correlates with **future changes in DVOL** at a 1-week horizon
(`vs_implied = pred_std − σ_implied_2h`, test corr +0.305, sign-hit 65%,
top-quantile train Sharpe ~+2). The hypothesis here is that the same
gradient signal exists between an SPX-vol model and VIX.

## Pipeline

```
scripts/05_download_ive_kibot.py            Kibot IVE 1-min bid/ask → per-year parquet
scripts/30_download_vix_yfinance.py         yfinance ^VIX daily → parquet
scripts/01_build_pdf_daily_open_anchor.py   per-RTH-day KDE PDFs (count-weighted)
scripts/02_build_pdf_daily_median_anchor.py median-center each PDF
scripts/03_make_trainval_test_index.py      verify split + dataset shapes
scripts/10_train_qm_hamiltonian.py          train two-head model
scripts/probe_vix_gradient.py               correlation(signal, ΔVIX) by horizon
scripts/vix_gradient_backtest.py            non-overlapping weekly trades
scripts/vix_sweep.py                        holding × quantile × signal grid

scripts/06_validate_count_vs_volume_pdf.py  validation probe (one-off)
```

## Decisions and adaptations vs. the BTC project

| Aspect            | BTC project                  | VIX fork                                       |
| ----------------- | ---------------------------- | ---------------------------------------------- |
| Underlying        | BTCUSDT (Binance)            | IVE (S&P 500 *Value* ETF, Kibot)               |
| Implied-vol idx   | DVOL (Deribit)               | ^VIX (yfinance)                                |
| Window cadence    | 2 hours, 24/7                | 1 RTH trading day (09:30–16:00 ET)             |
| Date range        | 2022-01 … 2026-04 (~4 yrs)   | 2010-01 … 2026-04 (~16 yrs)                    |
| PDF grid          | x ∈ [-0.08, +0.08], 128 bins | x ∈ [-0.12, +0.12], 128 bins (rescaled tails)  |
| KDE bandwidth     | 0.003                        | 0.0045 (same relative bandwidth)               |
| KDE weights       | Volume-weighted              | **Count-weighted** (Kibot has no volume col)   |
| Annualization     | N_2H_PER_YEAR ≈ 4383         | N_DAYS_PER_YEAR = 252                          |
| Implied-vol scale | (DVOL/100)/√N_2H             | (VIX/100)/√252                                 |
| Trade horizon     | 168h hold (1 week)           | 5 trading days hold (1 week)                   |
| Splits            | train: 2022–2025, test: 2026 | train: 2010–2022, val: 2023, test: 2024–2026   |

## Caveats

- **IVE is not full SPX.** IVE tracks the S&P 500 *Value* ETF (~600 large-
  cap value names). VIX is computed from full-SPX option prices. Returns
  correlate strongly but not exactly — there will be a residual basis
  between the model's underlying-return PDF and VIX. It is the best free
  intraday history available (Kibot 1-min from 2009-09); switch to SPY
  (paid) for live trading.
- **Count-weighted KDE.** The Kibot `tickbidask1` endpoint gives only
  1-min bid/ask OHLC — no volume. The original BTC pipeline used
  volume-weighted KDE; here we weight each 1-min bar uniformly. Validated
  by `scripts/06_validate_count_vs_volume_pdf.py` against recent yfinance
  data: median sym-KL = 0.0004 nats, median |Δstd|/std = 1.1% — the two
  methods are essentially equivalent at this scale.
- **Synthetic backtest PnL.** ΔVIX is unhedgeable directly; live trades
  would use VIX futures, which carry contango/roll costs not modelled
  here. The Sharpe and PnL numbers are upper-bound estimates of the raw
  signal edge.
- **Mid price.** We use `mid = (bid_close + ask_close) / 2` of each 1-min
  bar as the price for log-return computation.

## How to run

```bash
# 1. Create venv and install
python3 -m venv .venv
.venv/bin/pip install -e .

# 2. Ingest data (one-off; Kibot download is ~95 MB)
.venv/bin/python scripts/30_download_vix_yfinance.py
.venv/bin/python scripts/05_download_ive_kibot.py

# 3. Build PDFs
.venv/bin/python scripts/01_build_pdf_daily_open_anchor.py
.venv/bin/python scripts/02_build_pdf_daily_median_anchor.py
.venv/bin/python scripts/03_make_trainval_test_index.py    # sanity-check splits

# 4. Train (3 phases × 50 epochs, runs on GPU if available)
.venv/bin/python scripts/10_train_qm_hamiltonian.py \
    --output_dir runs/qm_vix_train

# 5. Probe + backtest (replace with your actual checkpoint path)
.venv/bin/python scripts/probe_vix_gradient.py     --checkpoint runs/qm_vix_train/best.pt
.venv/bin/python scripts/vix_gradient_backtest.py  --checkpoint runs/qm_vix_train/best.pt
.venv/bin/python scripts/vix_sweep.py              --checkpoint runs/qm_vix_train/best.pt
```

## Data layout

```
data/
├── raw/
│   ├── kibot/IVE/{YYYY}/bars_1m.parquet           # [timestamp, price, ask_close, bid_close]
│   └── yfinance/vix_daily_*.parquet                # [timestamp, open, high, low, close]
└── processed/
    ├── IVE_pdf_daily_logretOpen_uw_nx128_kde/{YYYY}/
    │   ├── pdfs_{YYYY}.npy                         # (T, 128) float32
    │   ├── anchors_open_{YYYY}.npy                 # (T,)     float32
    │   ├── times_{YYYY}.npy                        # (T,)     datetime64[ns]
    │   ├── x_grid_{YYYY}.npy                       # (128,)   float32
    │   └── meta_{YYYY}.json
    └── IVE_pdf_daily_logretMedian_uw_nx128_kde/    # same + medians_{YYYY}.npy
```

Counts after running: ~1.35M raw 1-min bars across 17 years; 4106 daily
PDFs split as train 3272 / val 250 / test 584 days.
