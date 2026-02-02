# IBKR_Trade Notes (Progress Summary)

This repository currently focuses on combining IB historical market data with FRED macro data and running a prototype Keras model in `backtrader_ml.py`.

## backtrader_ml.py (Current Behavior)
- Defines custom preprocessing layers:
  - `L0Increment_Preprocess_Layer`: exponential decay accumulator with trainable decay.
  - `AlignToGrid_Preprocess_Layer`: aligns sparse timestamps to a target grid, inserting fill values.
  - `NormGauss_Preprocess_Layer`: running mean/std normalization with stateful gating based on timestamps.
- `TestModel`:
  - Normalizes ES, GC, SOFR, T10YIE with `NormGauss_Preprocess_Layer` using timestamp gating.
  - Aligns WREPO to the primary time grid, forward-fills for “latest value” input, then applies L0 increment.
  - Supports L0 decay granularity: `wrepo_l0_granularity="daily"` or `"base"`.
  - Builds ratio features (e.g., `es / wrepo_l0`) with safe divide and finite guards, then normalizes them.
  - Concatenates normalized features into a dense stack for a prototype output.
- The debug block writes a `test.csv` with a labeled feature frame derived from the model’s input tensor.

## ibapi_utils.py (Current Behavior)
- `fetch_historical_dataframe` pulls IB historical bars with:
  - `format_date=2` by default and `date_format="unix"` output.
  - Optional debug printing of `bar.date`.
- `bars_to_dataframe` normalizes IB timestamps:
  - Handles numeric and string date formats.
  - Converts timezoned strings like `"YYYYMMDD HH:MM:SS US/Central"` to UTC.
  - Emits unix seconds when `date_format="unix"`.

## data_helpers.py (Current Behavior)
- Unified helpers for:
  - IB fetch + caching (`fetch_ib_bars_range`):
    - Intraday requests are chunked to <= 86400 seconds.
    - Cache files normalized for correct unix scale.
  - FRED fetch (`fetch_fred_series`) with optional backfill window.
  - Alignment (`build_alignment`):
    - Daily mode collapses to daily grid.
    - Base mode preserves the base series granularity.
    - Supports as-of merge, exact merge, and “include prior” for sparse series.
  - Plotting and CSV debug outputs.
- `build_ticker_data` is used by the model test to build a merged dataset with ES/GC and FRED series.

## Data Processing Summary
- **IB data**: parsed to unix seconds; intraday cached and de-duplicated.
- **FRED data**: fetched and aligned to the base series with as-of merges; optional backfill to include the latest value before the window.
- **WREPO**:
  - Aligned to the base grid.
  - Forward-filled to represent the “latest value.”
  - L0 increment is applied either daily or at the base cadence.
- **SOFR/T10YIE**:
  - Aligned via as-of merge and forward-filled for model input.

## IB Unix Timestamp Handling
- IB returns historical bar timestamps either as:
  - numeric epoch values (`format_date=2`), or
  - strings like `"YYYYMMDD HH:MM:SS US/Central"` (`format_date=1`).
- `ibapi_utils.bars_to_dataframe` normalizes both formats into **unix seconds**:
  - numeric values are scaled based on magnitude (ns/ms/s/short‑seconds),
  - timezoned strings are parsed and converted to UTC.
- All downstream helpers assume unix seconds:
  - `ensure_unix_column` and `to_unix_series` preserve scale and fix malformed values,
  - `build_alignment` carries a `date_unix` column forward into merged data,
  - model `primary_ts` is derived from `date_unix` to avoid 1970-date errors.

## Notes / Known Hot Spots
- If timestamps look like 1970, verify `date_unix` in the merged frame and ensure cache files are corrected.
- WREPO sparsity must be handled via as-of merge and “include prior” to keep a valid latest value.
- Ratio features should always use safe divide to avoid NaN/inf propagation.
