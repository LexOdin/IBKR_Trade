import pandas as pd
import tensorflow as tf


def build_ticker_specs():
    base = {"contract_month": "202603", "tz": "US/Eastern", "debug": True, "what_to_show": "MIDPOINT"}
    specs = [
        {"symbol": "ES", "exchange": "CME"},
        {"symbol": "GC", "exchange": "COMEX"},
    ]
    return [{**base, **spec} for spec in specs]


def build_fred_specs():
    base = {
        "apply_l0": False,
        "merge": "asof",
        "direction": "backward",
        "fill_method": None,
        "include_prior": True,
        "backfill_days": 400,
    }
    series = [
        ("WREPO", "wrepo"),
        ("SOFR", "sofr"),
        ("T10YIE", "t10yie"),
    ]
    return [{**base, "series_id": series_id, "value_col": value_col} for series_id, value_col in series]


def series_to_tensor(series, dtype=tf.float32):
    return tf.convert_to_tensor(series.to_numpy().reshape(1, -1, 1), dtype)


def numeric_ffill(series):
    return pd.to_numeric(series, errors="coerce").ffill().fillna(0.0)


def build_wrepo_updates(df):
    wrepo_series = pd.to_numeric(df["wrepo"], errors="coerce")
    wrepo_series = wrepo_series.mask(wrepo_series == 0).ffill()
    wrepo_delta = wrepo_series.diff()
    first_idx = wrepo_series.first_valid_index()
    if first_idx is not None:
        wrepo_delta.loc[first_idx] = wrepo_series.loc[first_idx]
    wrepo_mask = wrepo_delta.notna() & (wrepo_delta != 0)
    if first_idx is not None:
        wrepo_mask.loc[first_idx] = True
    wrepo_updates = pd.DataFrame(
        {
            "date_utc": df.loc[wrepo_mask, "date_utc"],
            "wrepo": wrepo_series.loc[wrepo_mask],
        }
    )
    wrepo_vals = series_to_tensor(wrepo_updates["wrepo"], tf.float32)
    wrepo_ts = tf.convert_to_tensor(wrepo_updates["date_utc"].astype("int64").to_numpy() // 10**9, tf.int64)
    return wrepo_vals, wrepo_ts


def primary_ts(df):
    if "date_unix" in df.columns:
        series = pd.to_numeric(df["date_unix"], errors="coerce").to_numpy()
        return tf.convert_to_tensor(series, tf.int64)
    return tf.convert_to_tensor(df["date_utc"].astype("int64").to_numpy() // 10**9, tf.int64)
