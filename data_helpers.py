from __future__ import annotations

from datetime import datetime, timedelta
import math
import hashlib
from pathlib import Path
from typing import Optional

import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import tensorflow as tf

from ibapi.contract import Contract
from ibapi_tutorials.ibapi_utils import fetch_historical_dataframe


_fred = None


def set_fred_client(fred_client) -> None:
    global _fred
    _fred = fred_client


def compute_duration(start_date: datetime, end_date: datetime, duration_unit: str) -> str:
    unit = duration_unit.upper()
    total_seconds = int((end_date - start_date).total_seconds())
    total_days = (end_date.date() - start_date.date()).days + 1

    if unit in {"S", "SEC", "SECS"}:
        return f"{max(1, total_seconds)} S"
    if unit in {"H", "HR", "HRS", "HOUR", "HOURS"}:
        return f"{max(1, total_seconds)} S"
    if unit == "D":
        return f"{max(1, total_days)} D"
    if unit == "W":
        return f"{max(1, math.ceil(total_days / 7))} W"
    if unit == "M":
        return f"{max(1, math.ceil(total_days / 30))} M"
    if unit == "Y":
        return f"{max(1, math.ceil(total_days / 365))} Y"
    raise ValueError(f"Unsupported duration_unit: {duration_unit}")


def is_intraday_bar_size(bar_size: str) -> bool:
    bs = bar_size.lower()
    return "sec" in bs or "min" in bs or "hour" in bs


def fetch_ib_bars_range(
    contract: Contract,
    start_date: datetime,
    end_date: datetime,
    bar_size: str,
    duration_unit: str,
    what_to_show: str = "TRADES",
    use_rth: int = 0,
    format_date: int = 1,
    client_id: int = 0,
    cache_dir: Optional[str] = "ib_cache",
    log_progress: bool = True,
    tz: str = "UTC",
    debug: bool = False,
) -> pd.DataFrame:
    def _normalize_unix_date(frame: pd.DataFrame) -> pd.DataFrame:
        if "date" not in frame.columns:
            return frame
        s_num = pd.to_numeric(frame["date"], errors="coerce")
        if not s_num.notna().any():
            return frame
        max_val = s_num.max(skipna=True)
        if pd.isna(max_val):
            return frame
        if max_val >= 10**12:
            frame = frame.copy()
            frame["date"] = (s_num / 1000).astype("Int64")
            return frame
        if max_val >= 10**9:
            frame = frame.copy()
            frame["date"] = s_num.astype("Int64")
            return frame
        if max_val >= 10**6:
            frame = frame.copy()
            frame["date"] = (s_num * 1000).astype("Int64")
            return frame
        return frame

    def _cache_is_valid(frame: pd.DataFrame) -> bool:
        if "date" not in frame.columns:
            return False
        s_num = pd.to_numeric(frame["date"], errors="coerce")
        if not s_num.notna().any():
            return False
        if "hour" in bar_size.lower():
            aligned = (s_num.dropna() % 3600 == 0).all()
            return bool(aligned)
        return True

    if not is_intraday_bar_size(bar_size):
        duration = compute_duration(start_date, end_date, duration_unit)
        return fetch_ib_bars(
            contract=contract,
            end_date=end_date,
            duration=duration,
            bar_size=bar_size,
            what_to_show=what_to_show,
            use_rth=use_rth,
            format_date=format_date,
            client_id=client_id,
            tz=tz,
            debug=debug,
        )

    cache_path = None
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        key = f"{contract.symbol}|{contract.secType}|{contract.exchange}|{contract.currency}|{getattr(contract,'lastTradeDateOrContractMonth','')}"
        key += f"|{start_date.isoformat()}|{end_date.isoformat()}|{bar_size}|{duration_unit}|{what_to_show}|{use_rth}|{format_date}"
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()
        cache_path = Path(cache_dir) / f"{digest}.csv"
        if cache_path.exists():
            cached = pd.read_csv(cache_path)
            cached = _normalize_unix_date(cached)
            if "date" in cached.columns and cached["date"].notna().any() and _cache_is_valid(cached):
                return cached

    max_seconds = 86400
    data = []
    cursor = start_date
    total_chunks = int(math.ceil((end_date - start_date).total_seconds() / max_seconds))
    chunk_idx = 0
    while cursor < end_date:
        chunk_end = min(cursor + timedelta(seconds=max_seconds), end_date)
        duration = f"{max(1, int((chunk_end - cursor).total_seconds()))} S"
        chunk_idx += 1
        if log_progress:
            print(f"[ib] chunk {chunk_idx}/{total_chunks} {contract.symbol} {bar_size} {cursor} -> {chunk_end}")
        data.append(
            fetch_ib_bars(
                contract=contract,
                end_date=chunk_end,
                duration=duration,
                bar_size=bar_size,
                what_to_show=what_to_show,
                use_rth=use_rth,
                format_date=format_date,
                client_id=client_id,
                tz=tz,
                debug=debug,
            )
        )
        cursor = chunk_end

    if not data:
        return pd.DataFrame()

    df = pd.concat(data, ignore_index=True)
    if "date" in df.columns:
        df = df.drop_duplicates(subset=["date"]).sort_values("date")
        df = _normalize_unix_date(df)
    if cache_path and "date" in df.columns and df["date"].notna().any():
        df.to_csv(cache_path, index=False)
    return df


def to_unix_series(values: pd.Series) -> pd.Series:
    s_num = pd.to_numeric(values, errors="coerce")
    if s_num.notna().any():
        max_val = s_num.max(skipna=True)
        if pd.notna(max_val) and 19000101 <= max_val <= 21001231:
            parsed = pd.to_datetime(s_num.astype("Int64").astype(str), format="%Y%m%d", errors="coerce", utc=True)
            return (parsed.astype("int64") // 10**9).astype("Int64")
        if pd.notna(max_val) and max_val >= 10**12:
            return (s_num / 1000).astype("Int64")
        if pd.notna(max_val) and max_val >= 10**9:
            return s_num.astype("Int64")
        if pd.notna(max_val) and max_val >= 10**6:
            return (s_num * 1000).astype("Int64")
    parsed = pd.to_datetime(values, errors="coerce", utc=True)
    return (parsed.astype("int64") // 10**9).astype("Int64")


def ensure_unix_column(df: pd.DataFrame, date_col: str, unix_col: str = "date_unix") -> pd.DataFrame:
    out = df.copy()
    out[unix_col] = to_unix_series(out[date_col])
    return out


def normalize_daily(df: pd.DataFrame, unix_col: str, date_col: str = "date_utc") -> pd.DataFrame:
    out = df.copy()
    out[date_col] = pd.to_datetime(out[unix_col], unit="s", utc=True).dt.normalize()
    return out


def collapse_daily(df: pd.DataFrame, date_col: str, agg_map: dict) -> pd.DataFrame:
    return df.groupby(date_col, as_index=False).agg(agg_map).sort_values(date_col)


def merge_asof_multi(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    date_col: str,
    value_cols: list[str],
    direction: str = "backward",
    fill_method: str = "bfill",
) -> pd.DataFrame:
    left_sorted = left_df.sort_values(date_col)
    right_sorted = right_df.sort_values(date_col)[[date_col] + value_cols]
    merged = pd.merge_asof(left_sorted, right_sorted, on=date_col, direction=direction)
    if fill_method:
        for col in value_cols:
            merged[col] = getattr(merged[col], fill_method)()
    return merged


def merge_exact(
    left_df: pd.DataFrame,
    right_df: pd.DataFrame,
    date_col: str,
    value_cols: list[str],
) -> pd.DataFrame:
    right_trim = right_df[[date_col] + value_cols]
    return left_df.merge(right_trim, on=date_col, how="left")


def filter_by_unix_range(df: pd.DataFrame, unix_col: str, start_unix: int, end_unix: int) -> pd.DataFrame:
    return df[(df[unix_col] >= start_unix) & (df[unix_col] <= end_unix)].copy()


def fetch_ib_bars(
    contract: Contract,
    end_date: datetime,
    duration: str,
    bar_size: str,
    what_to_show: str = "TRADES",
    use_rth: int = 0,
    format_date: int = 1,
    client_id: int = 0,
    tz: str = "UTC",
    debug: bool = False,
) -> pd.DataFrame:
    end_str = end_date.strftime("%Y%m%d-%H:%M:%S")
    try:
        bars = fetch_historical_dataframe(
            contract=contract,
            end_datetime=end_str,
            duration=duration,
            bar_size=bar_size,
            what_to_show=what_to_show,
            use_rth=use_rth,
            format_date=format_date,
            tz=tz,
            date_format="unix",
            timeout_s=30.0,
            client_id=client_id,
            debug=debug,
        )
    except TimeoutError:
        bars = fetch_historical_dataframe(
            contract=contract,
            end_datetime=end_str,
            duration=duration,
            bar_size=bar_size,
            what_to_show=what_to_show,
            use_rth=use_rth,
            format_date=format_date,
            tz=tz,
            date_format="unix",
            timeout_s=30.0,
            client_id=client_id + 1000,
            debug=debug,
        )
    if bars.empty:
        raise RuntimeError("IB historical data is empty.")
    return bars


def fetch_daily_mid(
    contract: Contract,
    start_date: datetime,
    end_date: datetime,
    client_id: int = 0,
) -> pd.DataFrame:
    duration_days = (end_date.date() - start_date.date()).days + 1
    df = fetch_ib_bars(
        contract=contract,
        end_date=end_date,
        duration=f"{duration_days} D",
        bar_size="1 day",
        what_to_show="TRADES",
        use_rth=0,
        format_date=1,
        client_id=client_id,
    )
    df = ensure_unix_column(df, "date", "date_unix")
    df["mid_hl"] = (df["high"] + df["low"]) / 2.0
    return df


def fetch_fred_series(series_id: str, start_date: datetime, end_date: datetime) -> pd.DataFrame:
    if _fred is None:
        raise RuntimeError("FRED client not set. Call set_fred_client(fred) first.")
    series = _fred.get_series(
        series_id,
        observation_start=start_date.strftime("%Y-%m-%d"),
        observation_end=end_date.strftime("%Y-%m-%d"),
    )
    df = series.reset_index()
    df.columns = ["date", "value"]
    df = ensure_unix_column(df, "date", "date_unix")
    max_val = df["date_unix"].max()
    if pd.notna(max_val) and max_val > 10**12:
        df["date_unix"] = (df["date_unix"] // 1000).astype("Int64")
    return df


def apply_l0increment(values: pd.Series, name: str, layer_cls) -> pd.Series:
    vals = values.astype(float).to_numpy()
    tensor = tf.convert_to_tensor(vals.reshape(1, -1, 1), tf.float32)
    out = layer_cls(name=name)(tensor).numpy().reshape(-1)
    return pd.Series(out, index=values.index)


def to_percent_delta(values: pd.Series) -> pd.Series:
    base = values.iloc[0]
    if pd.isna(base) or base == 0:
        return pd.Series([0.0] * len(values), index=values.index)
    return ((values.astype(float) / base) - 1.0) * 100.0


def add_percent_delta_column(df: pd.DataFrame, src_col: str, out_col: str | None = None) -> pd.DataFrame:
    out = df.copy()
    out_col = out_col or f"{src_col}_pct"
    out[out_col] = to_percent_delta(out[src_col])
    return out


def build_daily_merge(
    es_df: pd.DataFrame,
    wrepo_df: pd.DataFrame,
    start_unix: int,
    end_unix: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    es_df = filter_by_unix_range(es_df, "date_unix", start_unix, end_unix)
    wrepo_df = filter_by_unix_range(wrepo_df, "date_unix", start_unix, end_unix)
    if wrepo_df.empty:
        raise RuntimeError("WREPO data is empty after date filtering.")
    es_df = normalize_daily(es_df, "date_unix").sort_values("date_unix")
    wrepo_df = normalize_daily(wrepo_df, "date_unix").sort_values("date_unix")
    es_daily = collapse_daily(
        es_df,
        "date_utc",
        {
            "date_unix": "last",
            "mid_hl": "last",
            "open": "last",
            "high": "last",
            "low": "last",
            "close": "last",
            "volume": "last",
            "barCount": "last",
            "average": "last",
        },
    )
    es_plot = es_daily[["date_utc", "mid_hl"]].rename(columns={"mid_hl": "es_mid_hl"}).sort_values("date_utc")
    wrepo_plot = wrepo_df[["date_utc", "wrepo_l0"]]
    merged = merge_asof_multi(es_plot, wrepo_plot, "date_utc", ["wrepo_l0"])
    return es_df, wrepo_df, merged


def build_alignment(
    base_df: pd.DataFrame,
    base_value_col: str,
    start_unix: int,
    end_unix: int,
    base_agg_map: dict,
    extra_specs: list[dict],
    rename_base: bool = True,
    granularity: str = "daily",
) -> tuple[pd.DataFrame, list[pd.DataFrame], pd.DataFrame]:
    base_df = filter_by_unix_range(base_df, "date_unix", start_unix, end_unix)
    if base_df.empty:
        raise RuntimeError("Base data is empty after date filtering.")
    if granularity == "daily":
        base_df = normalize_daily(base_df, "date_unix").sort_values("date_unix")
        base_daily = collapse_daily(base_df, "date_utc", base_agg_map)
        base_out_col = f"base_{base_value_col}" if rename_base else base_value_col
        merged_cols = ["date_utc", base_value_col]
        if "date_unix" in base_df.columns and "date_unix" not in merged_cols:
            merged_cols.append("date_unix")
        if "mid_hl" in base_daily.columns and "mid_hl" not in merged_cols:
            merged_cols.append("mid_hl")
        merged = base_daily[merged_cols].rename(columns={base_value_col: base_out_col})
    else:
        base_df = base_df.sort_values("date_unix")
        if "date_utc" not in base_df.columns:
            base_df = base_df.copy()
            base_df["date_utc"] = pd.to_datetime(base_df["date_unix"], unit="s", utc=True)
        base_out_col = f"base_{base_value_col}" if rename_base else base_value_col
        merged_cols = ["date_utc", base_value_col]
        if "date_unix" in base_df.columns and "date_unix" not in merged_cols:
            merged_cols.append("date_unix")
        if "mid_hl" in base_df.columns and "mid_hl" not in merged_cols:
            merged_cols.append("mid_hl")
        merged = base_df[merged_cols].rename(columns={base_value_col: base_out_col})

    extras_out = []
    for spec in extra_specs:
        df = spec["df"]
        df = df[df["date_unix"] <= end_unix].copy()
        if spec.get("include_prior"):
            prior = df[df["date_unix"] < start_unix].tail(1)
            current = df[df["date_unix"] >= start_unix]
            df = pd.concat([prior, current], ignore_index=True)
        else:
            df = df[df["date_unix"] >= start_unix]
        if df.empty:
            if spec.get("allow_empty"):
                for col in spec["value_cols"]:
                    merged[col] = pd.NA
                extras_out.append(df)
                continue
            raise RuntimeError(f"{spec.get('name', 'extra')} data is empty after date filtering.")
        if granularity == "daily":
            df = normalize_daily(df, "date_unix").sort_values("date_unix")
        else:
            df = df.sort_values("date_unix")
            if "date_utc" not in df.columns:
                df = df.copy()
                df["date_utc"] = pd.to_datetime(df["date_unix"], unit="s", utc=True)
        extras_out.append(df)
        if spec.get("merge") == "exact":
            merged = merge_exact(merged, df, "date_utc", spec["value_cols"])
        else:
            merged = merge_asof_multi(
                merged,
                df[["date_utc"] + spec["value_cols"]],
                "date_utc",
                spec["value_cols"],
                direction=spec.get("direction") or "backward",
                fill_method=spec.get("fill_method", "bfill"),
            )

    if "date_unix" not in merged.columns or merged["date_unix"].isna().any():
        merged["date_unix"] = to_unix_series(merged["date_utc"])

    return base_df, extras_out, merged


def save_debug_csvs(es_df: pd.DataFrame, wrepo_df: pd.DataFrame, merged: pd.DataFrame) -> None:
    es_df.to_csv("es_debug.csv", index=False)
    wrepo_df.to_csv("wrepo_debug.csv", index=False)
    merged.to_csv("es_wrepo_merged.csv", index=False)


def plot_es_wrepo(merged: pd.DataFrame, title: str, filename: str) -> None:
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(merged["date_utc"], merged["es_mid_hl"].to_numpy(), color="tab:blue", label="ES (H+L)/2")
    ax1.set_ylabel("ES (H+L)/2", color="tab:blue")
    ax1.tick_params(axis="y", labelcolor="tab:blue")

    ax2 = ax1.twinx()
    ax2.step(merged["date_utc"], merged["wrepo_l0"].to_numpy(), where="post", color="tab:orange", label="WREPO L0Increment")
    ax2.set_ylabel("WREPO L0Increment", color="tab:orange")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    ax1.set_title(title)
    ax1.set_xlabel("Date (UTC)")
    ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    fig.autofmt_xdate(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)


def plot_multi_axis(
    df: pd.DataFrame,
    x_col: str,
    series_specs: list[dict],
    title: str,
    filename: str,
    x_label: str = "Date (UTC)",
) -> None:
    fig, ax1 = plt.subplots(figsize=(12, 6))
    axes = [ax1]
    for spec in series_specs:
        axis_idx = spec.get("axis", 0)
        while axis_idx >= len(axes):
            new_ax = axes[0].twinx()
            new_ax.patch.set_visible(False)
            axes.append(new_ax)
        ax = axes[axis_idx]
        if axis_idx > 0:
            ax.spines["right"].set_position(("axes", 1.0 + 0.08 * (axis_idx - 1)))
            ax.spines["right"].set_visible(True)
        ax.plot(
            df[x_col],
            df[spec["col"]].to_numpy(),
            color=spec.get("color"),
            label=spec.get("label", spec["col"]),
            drawstyle=spec.get("drawstyle"),
            zorder=spec.get("zorder", 2),
            marker=spec.get("marker"),
            markersize=spec.get("markersize", 4),
        )
        if "ylabel" in spec:
            ax.set_ylabel(spec["ylabel"], color=spec.get("color"))
            ax.tick_params(axis="y", labelcolor=spec.get("color"))

    axes[0].set_title(title)
    axes[0].set_xlabel(x_label)
    axes[0].xaxis.set_major_locator(mdates.AutoDateLocator())
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    handles = []
    labels = []
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        handles.extend(h)
        labels.extend(l)
    if handles:
        axes[0].legend(handles, labels, loc="upper left")
    fig.autofmt_xdate(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)


def build_ticker_chart(
    start_date: datetime,
    end_date: datetime,
    ticker_specs: list[dict],
    fred_specs: list[dict],
    bar_size: str,
    duration_unit: str,
    filename: str,
    title: str,
    include_pct: bool = True,
    client_id_start: int = 1,
    l0_layer_cls=None,
    base_prefix: Optional[str] = None,
) -> pd.DataFrame:
    start_unix = int(start_date.timestamp())
    end_unix = int(end_date.timestamp())

    ticker_dfs = []
    series_specs = []
    extra_specs = []
    for idx, spec in enumerate(ticker_specs):
        c = Contract()
        c.symbol = spec["symbol"]
        c.secType = spec.get("secType", "FUT")
        c.exchange = spec.get("exchange", "CME")
        c.currency = spec.get("currency", "USD")
        if "contract_month" in spec:
            c.lastTradeDateOrContractMonth = spec["contract_month"]

        df = fetch_ib_bars_range(
            contract=c,
            start_date=start_date,
            end_date=end_date,
            bar_size=bar_size,
            duration_unit=duration_unit,
            what_to_show=spec.get("what_to_show", "TRADES"),
            use_rth=spec.get("use_rth", 0),
            format_date=spec.get("format_date", 1),
            client_id=client_id_start + idx,
            cache_dir=spec.get("cache_dir", "ib_cache"),
            log_progress=spec.get("log_progress", True),
            tz=spec.get("tz", "UTC"),
            debug=spec.get("debug", False),
        )
        df = ensure_unix_column(df, "date", "date_unix")
        if idx == 0:
            mid_col = spec.get("mid_col", "mid_hl")
        else:
            mid_col = spec.get("mid_col", f"{spec['symbol'].lower()}_mid_hl")
        df[mid_col] = (df["high"] + df["low"]) / 2.0
        if include_pct:
            pct_col = spec.get("pct_col", f"{mid_col}_pct")
            df = add_percent_delta_column(df, mid_col, pct_col)
        ticker_dfs.append((spec, df, mid_col, pct_col if include_pct else None))

    base_spec, base_df, base_mid_col, base_pct_col = ticker_dfs[0]
    if base_prefix is None:
        base_prefix = base_spec["symbol"].lower()
    base_value_col = base_pct_col if include_pct else base_mid_col
    base_agg_map = {
        "date_unix": "last",
        base_mid_col: "last",
        "open": "last",
        "high": "last",
        "low": "last",
        "close": "last",
        "volume": "last",
        "barCount": "last",
        "average": "last",
    }
    if include_pct:
        base_agg_map[base_pct_col] = "last"

    for spec, df, mid_col, pct_col in ticker_dfs[1:]:
        cols = [mid_col]
        if include_pct and pct_col:
            cols.append(pct_col)
        extra_specs.append({"name": spec["symbol"], "df": df, "value_cols": cols})

    for fidx, fspec in enumerate(fred_specs):
        fetch_start = start_date
        if fspec.get("backfill_days"):
            fetch_start = start_date - timedelta(days=int(fspec["backfill_days"]))
        elif fspec.get("include_prior"):
            fetch_start = start_date - timedelta(days=400)
        fdf = fetch_fred_series(fspec["series_id"], fetch_start, end_date)
        val_col = fspec.get("value_col", fspec["series_id"].lower())
        fdf = fdf.rename(columns={"value": val_col})
        if fspec.get("apply_l0", False):
            if l0_layer_cls is None:
                raise RuntimeError("l0_layer_cls is required when apply_l0=True")
            out_col = fspec.get("out_col", f"{val_col}_l0")
            fdf[out_col] = apply_l0increment(fdf[val_col], name=out_col, layer_cls=l0_layer_cls)
            val_col = out_col
        extra_specs.append(
            {
                "name": fspec["series_id"],
                "df": fdf,
                "value_cols": [val_col],
                "merge": fspec.get("merge"),
                "allow_empty": fspec.get("allow_empty", True),
                "direction": fspec.get("direction"),
                "fill_method": fspec.get("fill_method"),
                "include_prior": fspec.get("include_prior", False),
            }
        )

    granularity = "daily" if not is_intraday_bar_size(bar_size) else "base"
    base_df, extras, merged = build_alignment(
        base_df=base_df,
        base_value_col=base_value_col,
        start_unix=start_unix,
        end_unix=end_unix,
        base_agg_map=base_agg_map,
        extra_specs=extra_specs,
        rename_base=False,
        granularity=granularity,
    )

    if base_prefix:
        rename_map = {}
        if base_mid_col in merged.columns:
            rename_map[base_mid_col] = f"{base_prefix}_{base_mid_col}"
        if include_pct and base_pct_col in merged.columns:
            rename_map[base_pct_col] = f"{base_prefix}_{base_pct_col}"
        if rename_map:
            merged = merged.rename(columns=rename_map)
            base_mid_col = rename_map.get(base_mid_col, base_mid_col)
            if include_pct:
                base_pct_col = rename_map.get(base_pct_col, base_pct_col)

    base_label = base_spec.get("label", base_spec["symbol"])
    series_specs.append({"col": base_mid_col, "label": f"{base_label} (H+L)/2", "color": base_spec.get("color", "tab:blue"), "axis": 0})
    if include_pct:
        series_specs.append({"col": base_pct_col, "label": f"{base_label} %Δ", "color": base_spec.get("pct_color", "tab:green"), "axis": 1})

    axis_idx = 0
    for spec, df, mid_col, pct_col in ticker_dfs[1:]:
        #series_specs.append({"col": mid_col, "label": f"{spec.get('label', spec['symbol'])} (H+L)/2", "color": spec.get("color"), "axis": 0})
        if include_pct and pct_col:
            series_specs.append({"col": pct_col, "label": f"{spec.get('label', spec['symbol'])} %Δ", "color": spec.get("pct_color"), "axis": 1})
        axis_idx = max(axis_idx, 1)

    for fspec in fred_specs:
        base_val = fspec.get("value_col", fspec["series_id"].lower())
        out_col = fspec.get("out_col", f"{base_val}_l0" if fspec.get("apply_l0") else base_val)
        if out_col not in merged.columns and base_val in merged.columns:
            out_col = base_val
        if out_col not in merged.columns:
            raise RuntimeError(f"Expected column '{out_col}' not found in merged. Columns: {list(merged.columns)}")
        axis_idx += 1
        series_specs.append({"col": out_col, "label": fspec.get("label", fspec["series_id"]), "color": fspec.get("color"), "axis": axis_idx, "drawstyle": fspec.get("drawstyle", "steps-post")})

    plot_multi_axis(merged, "date_utc", series_specs, title, filename)
    return merged


def build_ticker_data(
    start_date: datetime,
    end_date: datetime,
    ticker_specs: list[dict],
    fred_specs: list[dict],
    bar_size: str,
    duration_unit: str,
    include_pct: bool = True,
    client_id_start: int = 1,
    l0_layer_cls=None,
    base_prefix: Optional[str] = None,
) -> pd.DataFrame:
    start_unix = int(start_date.timestamp())
    end_unix = int(end_date.timestamp())

    ticker_dfs = []
    extra_specs = []
    for idx, spec in enumerate(ticker_specs):
        c = Contract()
        c.symbol = spec["symbol"]
        c.secType = spec.get("secType", "FUT")
        c.exchange = spec.get("exchange", "CME")
        c.currency = spec.get("currency", "USD")
        if "contract_month" in spec:
            c.lastTradeDateOrContractMonth = spec["contract_month"]

        df = fetch_ib_bars_range(
            contract=c,
            start_date=start_date,
            end_date=end_date,
            bar_size=bar_size,
            duration_unit=duration_unit,
            what_to_show=spec.get("what_to_show", "TRADES"),
            use_rth=spec.get("use_rth", 0),
            format_date=spec.get("format_date", 1),
            client_id=client_id_start + idx,
            cache_dir=spec.get("cache_dir", "ib_cache"),
            log_progress=spec.get("log_progress", True),
            tz=spec.get("tz", "UTC"),
            debug=spec.get("debug", False),
        )
        df = ensure_unix_column(df, "date", "date_unix")
        if idx == 0:
            mid_col = spec.get("mid_col", "mid_hl")
        else:
            mid_col = spec.get("mid_col", f"{spec['symbol'].lower()}_mid_hl")
        df[mid_col] = (df["high"] + df["low"]) / 2.0
        pct_col = None
        if include_pct:
            pct_col = spec.get("pct_col", f"{mid_col}_pct")
            df = add_percent_delta_column(df, mid_col, pct_col)
        ticker_dfs.append((spec, df, mid_col, pct_col))

    base_spec, base_df, base_mid_col, base_pct_col = ticker_dfs[0]
    if base_prefix is None:
        base_prefix = base_spec["symbol"].lower()
    base_value_col = base_pct_col if include_pct else base_mid_col
    base_agg_map = {
        "date_unix": "last",
        base_mid_col: "last",
        "open": "last",
        "high": "last",
        "low": "last",
        "close": "last",
        "volume": "last",
        "barCount": "last",
        "average": "last",
    }
    if include_pct and base_pct_col:
        base_agg_map[base_pct_col] = "last"

    for spec, df, mid_col, pct_col in ticker_dfs[1:]:
        cols = [mid_col]
        if include_pct and pct_col:
            cols.append(pct_col)
        extra_specs.append({"name": spec["symbol"], "df": df, "value_cols": cols})

    for fspec in fred_specs:
        fetch_start = start_date
        if fspec.get("backfill_days"):
            fetch_start = start_date - timedelta(days=int(fspec["backfill_days"]))
        elif fspec.get("include_prior"):
            fetch_start = start_date - timedelta(days=400)
        fdf = fetch_fred_series(fspec["series_id"], fetch_start, end_date)
        val_col = fspec.get("value_col", fspec["series_id"].lower())
        fdf = fdf.rename(columns={"value": val_col})
        if fspec.get("apply_l0", False):
            if l0_layer_cls is None:
                raise RuntimeError("l0_layer_cls is required when apply_l0=True")
            out_col = fspec.get("out_col", f"{val_col}_l0")
            fdf[out_col] = apply_l0increment(fdf[val_col], name=out_col, layer_cls=l0_layer_cls)
            val_col = out_col
        extra_specs.append(
            {
                "name": fspec["series_id"],
                "df": fdf,
                "value_cols": [val_col],
                "merge": fspec.get("merge"),
                "allow_empty": fspec.get("allow_empty", True),
                "direction": fspec.get("direction"),
                "fill_method": fspec.get("fill_method"),
                "include_prior": fspec.get("include_prior", False),
            }
        )

    granularity = "daily" if not is_intraday_bar_size(bar_size) else "base"
    base_df, extras, merged = build_alignment(
        base_df=base_df,
        base_value_col=base_value_col,
        start_unix=start_unix,
        end_unix=end_unix,
        base_agg_map=base_agg_map,
        extra_specs=extra_specs,
        rename_base=False,
        granularity=granularity,
    )

    if base_prefix:
        rename_map = {}
        if base_mid_col in merged.columns:
            rename_map[base_mid_col] = f"{base_prefix}_{base_mid_col}"
        if include_pct and base_pct_col in merged.columns:
            rename_map[base_pct_col] = f"{base_prefix}_{base_pct_col}"
        if rename_map:
            merged = merged.rename(columns=rename_map)

    return merged
