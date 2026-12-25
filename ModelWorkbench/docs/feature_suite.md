# Feature Suite v0 (draft)

Purpose: one small, frozen feature set for screening labels (classification and regression),
then for training LightGBM and TCN, and later TabPFN-style models. Nothing here is implemented
or validated yet. Windows are starting points for 1-minute bars.

## Design rules

- Causal: a value at bar `t` uses only bars closed by `t`.
- Scale-free: divide by ATR or volatility. No raw price-unit columns.
- Finite memory: no cumulative series (OBV, NVI), so bulk and live values match.
- MT5 terminal data only.
- Explicit schema (name, group, type, lookback), not prefix or value-based type detection.

Notation: `ATR` = ATR(14); `σ60` = standard deviation of 1-bar log returns over 60 bars;
`EPS` guards every division.

## Core set (24)

| Group | Feature | Definition |
|---|---|---|
| Bar | `ret_1` | `ln(C/C[-1]) / σ60` |
| Bar | `range_atr` | `(H-L) / ATR` |
| Bar | `close_loc` | `(C-L) / (H-L)`, 0.5 on zero range |
| Bar | `wick_imb` | `(lower_wick - upper_wick) / (H-L)` |
| Trend | `mom_5`, `mom_15`, `mom_60` | `ln(C/C[-n]) / (σ60·√n)` |
| Trend | `ema_dist_21` | `(C - EMA21) / ATR` |
| Trend | `ema_spread_21_100` | `(EMA21 - EMA100) / ATR` |
| Trend | `er_30` | Kaufman efficiency ratio |
| Trend | `adx_14` | `ADX / 100` |
| Location | `loc_60`, `loc_240` | `(C - LL_n) / (HH_n - LL_n)` |
| Location | `vwap_dist_240` | `(C - VWAP240) / ATR` |
| Volatility | `atr_rel` | `ln(ATR / mean(ATR, 1440))` |
| Volatility | `vol_ratio` | `ln(rv10 / rv60)` |
| Volatility | `intrabar_noise` | `ln(Parkinson_vol_20 / rv20)` |
| Activity | `rvol` | `ln((V+1) / (median(V, 240)+1))`, tick volume |
| Cost | `spread_atr` | `spread·point / ATR` (requires adding MT5 `spread` to the dataset) |
| Time | `tod_sin`, `tod_cos` | minute of day; confirm broker time zone and DST handling |
| HTF | `h15_ema_spread`, `h60_ema_spread` | `(EMA8 - EMA21) / ATR` on completed bars |
| HTF | `h60_er` | efficiency ratio (10) on completed H1 bars |

Warm-up: at least 1440 bars, and verify EMA/ATR/ADX convergence at the live buffer length.

## Challenger features (admit only if they add out-of-sample value)

`run_len` (capped), variance ratio, return autocorrelation, `gap_atr`, Bollinger/Keltner squeeze,
`rsi_14`, day of week, time-of-day-adjusted `rvol`, round-number distance, causal regime.

## Label-conditional columns

For side-conditional or meta-labels, add `side`, and multiply directional features (returns,
momentum, EMA/VWAP distances, `wick_imb`) by `side`. Map `close_loc` and `loc_n` to `1-x` for
shorts. Keep these variants separate from the side-agnostic core.

## Per-model views

| Model | Input | Notes |
|---|---|---|
| LightGBM | Core at `t`, optionally a few lags or deltas of surviving features | No scaling |
| TCN | Core as sequence channels, no explicit lags | Train-fitted robust scaling, clip ±5; receptive field must cover `SEQ_LEN` |
| TabPFN-style | 15-25 cluster representatives | Chronologically safe row subsample; check the chosen model's size limits |

## Screening protocol

1. **Freeze the features** while comparing labels, so only the label changes.
2. **Targets.** Classification: TP-before-SL per side. Regression: forward return, MFE and MAE
   in ATR units at 5/15/60 bars, and net R after cost.
3. **Splits.** Walk-forward. Purge every training row whose label ends inside the test window,
   then embargo. Weight or thin overlapping labels. Keep a final untouched holdout.
4. **Metrics per fold.** Classification: log loss against base rate, AUC, PR-AUC lift, net R of
   the top decile. Regression: Spearman IC and its mean/std across folds, MAE against a constant.
5. **Null checks.** Block-shuffled labels and a random-noise feature set the floor.
6. **Label report.** Base rate, unresolved %, label duration, overlap, stability by
   year and session, and net expectancy.

## Redundancy and quality checks

Fit every selection step on training folds only.

| Check | Starting rule |
|---|---|
| Hygiene | No inf; investigate post-warm-up NaN; drop constants and duplicates |
| Pairwise correlation | Cluster on `1 - abs(Spearman)`; one representative where `abs(ρ) > 0.85` |
| Correlation stability | Also check by fold, year and session |
| Multicollinearity | Review VIF > 5 (catches combinations that pairwise checks miss) |
| Nonlinear redundancy | Mutual information on surviving suspicious pairs |
| Importance | Permute whole clusters on validation data; keep if positive in ≥70% of folds. Not LightGBM gain |
| TCN importance | Permute a channel's whole window across samples |
| Ablation | Retrain without each group; a challenger must beat fold-to-fold noise |
| Drift | Flag PSI > 0.25; run train-vs-test adversarial validation |
| Leakage | Values at `t` are unchanged when future bars are removed or altered |
| Live parity | Bulk and live-buffer values agree within tolerance |

Choose a cluster representative by training-fold stability, then lowest cost and shortest
lookback. Expect overlap among `mom_5`, `ema_dist_21` and `close_loc`, and between the longer
trend features.

## Fix before trusting label screening

In `Learn/labels.py`:

1. `_compute_outcomes_nb` tests TP first, so a same-bar TP/SL hit is a **win**.
   `outcome_calculation.md` says SL wins.
2. It never checks that the stop entry filled, so a fall to SL without reaching entry is a
   **loss**. `causal_triple_barrier_hilow_trend_labeler` has the same pattern.
3. It has no horizon and returns no exit index, which purging needs.

In `Learn/features.py`, `fl_slope_*_norm` divides a log-price slope by a price-unit ATR, so it is
not comparable across instruments.
