from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import hashlib
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import tensorflow as tf
from dateutil import tz as dateutil_tz
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from ibapi.contract import Contract
from ibapi_tutorials.ibapi_utils import fetch_historical_dataframe, fetch_historical_ticks_dataframe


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
    log_prefix: Optional[str] = None,
    tz: str = "UTC",
    debug: bool = False,
) -> pd.DataFrame:
    prefix = f"[{log_prefix}] " if log_prefix else ""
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

    def _min_bars_for_size() -> int:
        bs = bar_size.lower()
        if "hour" in bs:
            return 8
        return 1

    def _bar_count(frame: pd.DataFrame) -> int:
        if "date" in frame.columns:
            return int(frame["date"].nunique())
        return int(len(frame))

    def _cache_is_valid(frame: pd.DataFrame) -> bool:
        if "__empty_ok" in frame.columns and len(frame) == 0:
            return True
        if "date" not in frame.columns:
            return False
        s_num = pd.to_numeric(frame["date"], errors="coerce")
        if not s_num.notna().any():
            return False
        if "hour" in bar_size.lower():
            offsets = (s_num.dropna() % 3600)
            aligned = ((offsets == 0) | (offsets == 1800)).all()
            if not bool(aligned):
                return False
        min_bars = _min_bars_for_size()
        if min_bars > 1:
            if "__sparse_ok" in frame.columns:
                return True
            return _bar_count(frame) >= min_bars
        return True

    def _is_continuous(contract_obj: Contract) -> bool:
        return getattr(contract_obj, "secType", "").upper() == "CONTFUT"

    def _contfut_end_filter() -> datetime:
        tzinfo = start_date.tzinfo or end_date.tzinfo
        now = datetime.now(tz=tzinfo) if tzinfo else datetime.utcnow()
        return min(end_date, now)

    if _is_continuous(contract):
        end_cap = _contfut_end_filter()
        if cache_dir:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            key = f"{contract.symbol}|{contract.secType}|{contract.exchange}|{contract.currency}|{getattr(contract,'lastTradeDateOrContractMonth','')}"
            key += f"|{bar_size}|{duration_unit}|{what_to_show}|{use_rth}|{format_date}|{tz}"
            digest = hashlib.md5(key.encode("utf-8")).hexdigest()
            cache_path = Path(cache_dir) / f"contfut_{digest}.csv"
            if cache_path.exists():
                cached = pd.read_csv(cache_path)
                cached = _normalize_unix_date(cached)
                if _cache_is_valid(cached):
                    start_unix = int(start_date.timestamp())
                    end_unix = int(end_cap.timestamp())
                    if "date" in cached.columns and cached["date"].notna().any():
                        if is_intraday_bar_size(bar_size):
                            return cached[(cached["date"] >= start_unix) & (cached["date"] <= end_unix)].copy()
                        min_unix = int(pd.to_numeric(cached["date"], errors="coerce").min())
                        max_unix = int(pd.to_numeric(cached["date"], errors="coerce").max())
                        if min_unix <= start_unix and max_unix >= end_unix:
                            return cached[(cached["date"] >= start_unix) & (cached["date"] <= end_unix)].copy()

        if is_intraday_bar_size(bar_size):
            total_seconds = int((end_cap - start_date).total_seconds())
            if total_seconds > 86400:
                if log_progress:
                    print(f"{prefix}[ib] contfut intraday capped to 1 D for {contract.symbol} {bar_size}")
                duration = "1 D"
            else:
                duration = f"{max(1, total_seconds)} S"
        else:
            duration = compute_duration(start_date, end_cap, duration_unit)
        df = fetch_ib_bars(
            contract=contract,
            end_date=end_cap,
            duration=duration,
            bar_size=bar_size,
            what_to_show=what_to_show,
            use_rth=use_rth,
            format_date=format_date,
            client_id=client_id,
            tz=tz,
            debug=debug,
        )
        if "date" in df.columns:
            df = df.drop_duplicates(subset=["date"]).sort_values("date")
            df = _normalize_unix_date(df)
            start_unix = int(start_date.timestamp())
            end_unix = int(end_cap.timestamp())
            df = df[(df["date"] >= start_unix) & (df["date"] <= end_unix)]
        if cache_dir and "date" in df.columns and df["date"].notna().any():
            if "is_generated" not in df.columns:
                df = df.copy()
                df["is_generated"] = 0
            df.to_csv(cache_path, index=False)
        return df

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

    def _day_floor(dt: datetime) -> datetime:
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)

    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        key = f"{contract.symbol}|{contract.secType}|{contract.exchange}|{contract.currency}|{getattr(contract,'lastTradeDateOrContractMonth','')}"
        key += f"|{bar_size}|{duration_unit}|{what_to_show}|{use_rth}|{format_date}|{tz}"
        digest = hashlib.md5(key.encode("utf-8")).hexdigest()
        data = []
        day_cursor = _day_floor(start_date)
        day_end = _day_floor(end_date) + timedelta(days=1)
        while day_cursor < day_end:
            day_key = day_cursor.strftime("%Y%m%d")
            cache_path = Path(cache_dir) / f"intraday_{digest}_{day_key}.csv"
            cached = None
            if cache_path.exists():
                cached = pd.read_csv(cache_path)
                cached = _normalize_unix_date(cached)
                if _cache_is_valid(cached):
                    if log_progress:
                        if "date" in cached.columns and cached["date"].notna().any():
                            min_unix = int(pd.to_numeric(cached["date"], errors="coerce").min())
                            max_unix = int(pd.to_numeric(cached["date"], errors="coerce").max())
                            print(f"{prefix}[cache] hit {contract.symbol} {bar_size} {day_cursor.date()} rows={len(cached)} range={min_unix}->{max_unix}")
                        else:
                            print(f"{prefix}[cache] hit {contract.symbol} {bar_size} {day_cursor.date()} rows=0 (empty)")
                    data.append(cached)
                    day_cursor += timedelta(days=1)
                    continue
                if log_progress:
                    rows = len(cached)
                    print(f"{prefix}[cache] invalid {contract.symbol} {bar_size} {day_cursor.date()} rows={rows}")

            if log_progress:
                print(f"{prefix}[cache] miss {contract.symbol} {bar_size} {day_cursor.date()} -> {cache_path} -> querying IB")
                print(f"{prefix}[ib] day {contract.symbol} {bar_size} {day_cursor.date()}")
            day_fetch_end = day_cursor + timedelta(days=1)
            min_bars = _min_bars_for_size()
            try:
                if log_progress:
                    print(f"{prefix}[ib] request {contract.symbol} {bar_size} {day_cursor.date()} what={what_to_show}")
                t0 = time.monotonic()
                df = fetch_ib_bars(
                    contract=contract,
                    end_date=day_fetch_end,
                    duration="1 D",
                    bar_size=bar_size,
                    what_to_show=what_to_show,
                    use_rth=use_rth,
                    format_date=format_date,
                    client_id=client_id,
                    tz=tz,
                    debug=debug,
                )
                if log_progress:
                    print(f"{prefix}[ib] response {contract.symbol} rows={len(df)} elapsed={time.monotonic() - t0:.2f}s")
            except RuntimeError as exc:
                if "empty" in str(exc).lower():
                    if log_progress:
                        print(f"{prefix}[ib] empty {contract.symbol} {bar_size} {day_cursor.date()} -> caching empty")
                    df = pd.DataFrame(columns=["date", "open", "high", "low", "close", "volume"])
                    df["__empty_ok"] = []
                    df.to_csv(cache_path, index=False)
                    data.append(df)
                    day_cursor += timedelta(days=1)
                    continue
                if what_to_show.upper() == "MIDPOINT":
                    if log_progress:
                        print(f"{prefix}[ib] retry {contract.symbol} {bar_size} {day_cursor.date()} with BID_ASK")
                        print(f"{prefix}[ib] request {contract.symbol} {bar_size} {day_cursor.date()} what=BID_ASK")
                    t0 = time.monotonic()
                    df = fetch_ib_bars(
                        contract=contract,
                        end_date=day_fetch_end,
                        duration="1 D",
                        bar_size=bar_size,
                        what_to_show="BID_ASK",
                        use_rth=use_rth,
                        format_date=format_date,
                        client_id=client_id,
                        tz=tz,
                        debug=debug,
                    )
                    if log_progress:
                        print(f"{prefix}[ib] response {contract.symbol} rows={len(df)} elapsed={time.monotonic() - t0:.2f}s")
                else:
                    raise
            if "date" in df.columns:
                df = df.drop_duplicates(subset=["date"]).sort_values("date")
                df = _normalize_unix_date(df)
            bar_count = _bar_count(df)
            if min_bars > 1 and bar_count < min_bars and what_to_show.upper() == "MIDPOINT":
                if log_progress:
                    print(f"{prefix}[ib] sparse {bar_count} bars for MIDPOINT {contract.symbol} {bar_size} {day_cursor.date()} -> retry BID_ASK")
                df_alt = fetch_ib_bars(
                    contract=contract,
                    end_date=day_fetch_end,
                    duration="1 D",
                    bar_size=bar_size,
                    what_to_show="BID_ASK",
                    use_rth=use_rth,
                    format_date=format_date,
                    client_id=client_id,
                    tz=tz,
                    debug=debug,
                )
                if "date" in df_alt.columns:
                    df_alt = df_alt.drop_duplicates(subset=["date"]).sort_values("date")
                    df_alt = _normalize_unix_date(df_alt)
                if _bar_count(df_alt) > bar_count:
                    df = df_alt
                    bar_count = _bar_count(df)
            if min_bars > 1 and bar_count < min_bars:
                if log_progress:
                    print(f"{prefix}[ib] sparse {bar_count} bars accepted for {contract.symbol} {bar_size} {day_cursor.date()}")
                df = df.copy()
                df["__sparse_ok"] = 1
            if "date" in df.columns and df["date"].notna().any():
                if "is_generated" not in df.columns:
                    df = df.copy()
                    df["is_generated"] = 0
                df.to_csv(cache_path, index=False)
            data.append(df)
            day_cursor += timedelta(days=1)

        if not data:
            return pd.DataFrame()
        df = pd.concat(data, ignore_index=True)
        if "date" in df.columns:
            df = df.drop_duplicates(subset=["date"]).sort_values("date")
            df = _normalize_unix_date(df)
            start_unix = int(start_date.timestamp())
            end_unix = int(end_date.timestamp())
            df = df[(df["date"] >= start_unix) & (df["date"] <= end_unix)]
        return df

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
            print(f"{prefix}[ib] chunk {chunk_idx}/{total_chunks} {contract.symbol} {bar_size} {cursor} -> {chunk_end}")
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
    return df


def _bar_size_to_freq(bar_size: str) -> str:
    parts = bar_size.strip().lower().split()
    if not parts:
        raise ValueError(f"Invalid bar_size: {bar_size}")
    try:
        qty = int(parts[0])
    except ValueError as exc:
        raise ValueError(f"Invalid bar_size: {bar_size}") from exc
    unit = parts[1] if len(parts) > 1 else ""
    if unit.startswith("hour"):
        return f"{qty}h"
    if unit.startswith("min"):
        return f"{qty}min"
    if unit.startswith("sec"):
        return f"{qty}s"
    if unit.startswith("day"):
        return f"{qty}D"
    raise ValueError(f"Unsupported bar_size for ticks: {bar_size}")


def ticks_to_bars(
    ticks: pd.DataFrame,
    bar_size: str,
    tz: str = "UTC",
) -> pd.DataFrame:
    if ticks.empty or "time" not in ticks.columns:
        return pd.DataFrame()
    freq = _bar_size_to_freq(bar_size)
    df = ticks.copy()
    df["time"] = pd.to_numeric(df["time"], errors="coerce")
    df = df[df["time"].notna()]
    if df.empty:
        return pd.DataFrame()

    dt = pd.to_datetime(df["time"].astype("int64"), unit="s", utc=True)
    if tz and tz != "UTC":
        dt = dt.dt.tz_convert(tz)
    df["bar_time"] = dt.dt.floor(freq)
    df = df.sort_values("time")
    last = df.groupby("bar_time", as_index=False).tail(1)
    bid = pd.to_numeric(last.get("bid"), errors="coerce")
    ask = pd.to_numeric(last.get("ask"), errors="coerce")
    mid = (bid + ask) / 2.0
    bar_time = last["bar_time"]
    if tz and tz != "UTC":
        bar_time = bar_time.dt.tz_convert("UTC")
    bar_ns = bar_time.to_numpy(dtype="int64")
    date_series = pd.Series(bar_ns // 10**9, dtype="Int64")
    max_date = pd.to_numeric(date_series, errors="coerce").max()
    if pd.notna(max_date) and max_date < 10**9 and max_date > 10**6:
        date_series = (date_series * 1000).astype("Int64")
    out = pd.DataFrame(
        {
            "date": date_series,
            "open": mid,
            "high": ask,
            "low": bid,
            "close": mid,
            "volume": 0,
            "barCount": 1,
            "average": mid,
            "bid": bid,
            "ask": ask,
            "bid_size": pd.to_numeric(last.get("bid_size"), errors="coerce"),
            "ask_size": pd.to_numeric(last.get("ask_size"), errors="coerce"),
            "spread": ask - bid,
        }
    )
    return out.dropna(subset=["date"])


def fetch_ib_ticks_range(
    contract: Contract,
    start_date: datetime,
    end_date: datetime,
    bar_size: str,
    what_to_show: str = "BID_ASK",
    use_rth: int = 0,
    client_id: int = 0,
    cache_dir: Optional[str] = "ib_cache",
    log_progress: bool = True,
    log_prefix: Optional[str] = None,
    tz: str = "UTC",
    debug: bool = False,
    max_ticks: int = 1000,
    timeout_s: float = 30.0,
    progress_bar: bool = False,
) -> pd.DataFrame:
    prefix = f"[{log_prefix}] " if log_prefix else ""
    use_tqdm = bool(progress_bar and tqdm is not None)
    def _inline_log(msg: str):
        print(msg, end="\r", flush=True)
    def _normalize_unix_date(frame: pd.DataFrame) -> pd.DataFrame:
        if "time" not in frame.columns:
            return frame
        s_num = pd.to_numeric(frame["time"], errors="coerce")
        if not s_num.notna().any():
            return frame
        max_val = s_num.max(skipna=True)
        if pd.isna(max_val):
            return frame
        if max_val >= 10**12:
            frame = frame.copy()
            frame["time"] = (s_num / 1000).astype("Int64")
            return frame
        if max_val >= 10**9:
            frame = frame.copy()
            frame["time"] = s_num.astype("Int64")
            return frame
        if max_val >= 10**6:
            frame = frame.copy()
            frame["time"] = (s_num * 1000).astype("Int64")
            return frame
        return frame

    def _day_floor(dt: datetime) -> datetime:
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)

    def _fetch_day(day_start: datetime, day_end: datetime) -> pd.DataFrame:
        cursor = day_start
        chunks = []
        last_time = None
        bar = None
        total_seconds = (day_end - day_start).total_seconds()
        total_minutes = total_seconds / 60.0 if total_seconds > 0 else None
        if use_tqdm:
            bar = tqdm(
                desc=f"{prefix}ticks {contract.symbol} {day_start.date()} (minutes covered)",
                unit="min",
                total=total_minutes if total_minutes and total_minutes > 0 else None,
                bar_format="{l_bar}{bar:30}{r_bar} ETA={remaining}",
                ncols=80,
                dynamic_ncols=True,
            )
        last_cursor = cursor
        while cursor < day_end:
            df_chunk = None
            for attempt in range(2):
                rows = 0
                try:
                    if log_progress and bar is None:
                        msg = f"{prefix}[ticks] request {contract.symbol} {bar_size} {cursor} -> {day_end} attempt {attempt + 1}"
                        _inline_log(msg)
                    t0 = time.monotonic()
                    df_chunk = fetch_historical_ticks_dataframe(
                        contract=contract,
                        start_datetime=cursor,
                        end_datetime=day_end,
                        what_to_show=what_to_show,
                        use_rth=use_rth,
                        max_ticks=max_ticks,
                        client_id=client_id + (attempt * 1000),
                        tz=tz,
                        debug=debug,
                        timeout_s=timeout_s,
                    )
                    if log_progress and bar is None:
                        t1 = time.monotonic()
                        rows = 0 if df_chunk is None else len(df_chunk)
                        msg = f"{prefix}[ticks] response {contract.symbol} rows={rows} elapsed={t1 - t0:.2f}s"
                        _inline_log(msg)
                    if bar is not None:
                        bar.set_postfix_str(f"cursor={cursor} rows={rows}")
                    break
                except TimeoutError:
                    if log_progress and bar is None:
                        msg = f"{prefix}[ib] tick timeout {contract.symbol} {bar_size} {day_start.date()} attempt {attempt + 1}"
                        _inline_log(msg)
                    df_chunk = None
            if df_chunk is None:
                break
            if df_chunk.empty:
                break
            df_chunk = _normalize_unix_date(df_chunk)
            chunks.append(df_chunk)
            max_time = pd.to_numeric(df_chunk["time"], errors="coerce").max()
            if pd.isna(max_time):
                break
            if last_time is not None and max_time <= last_time:
                break
            last_time = max_time
            new_cursor = datetime.fromtimestamp(int(max_time) + 1, tz=timezone.utc)
            if new_cursor > day_end:
                new_cursor = day_end
            if bar is not None:
                advance = max(0.0, (new_cursor - last_cursor).total_seconds() / 60.0)
                if advance > 0:
                    bar.update(advance)
                    bar.set_postfix_str(f"cursor={new_cursor} rows={rows}")
            last_cursor = new_cursor
            cursor = new_cursor
            if cursor >= day_end:
                break
        if bar is not None:
            bar.close()
        if not chunks:
            return pd.DataFrame()
        df_all = pd.concat(chunks, ignore_index=True)
        if "time" in df_all.columns:
            df_all = df_all.drop_duplicates(subset=["time", "bid", "ask"]).sort_values("time")
            start_unix = int(day_start.timestamp())
            end_unix = int(day_end.timestamp())
            df_all = df_all[(df_all["time"] >= start_unix) & (df_all["time"] < end_unix)]
        return df_all

    data = []
    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    key = f"{contract.symbol}|{contract.secType}|{contract.exchange}|{contract.currency}|{getattr(contract,'lastTradeDateOrContractMonth','')}"
    key += f"|{bar_size}|{what_to_show}|{use_rth}|{tz}"
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    day_cursor = _day_floor(start_date)
    day_end = _day_floor(end_date) + timedelta(days=1)
    while day_cursor < day_end:
        day_key = day_cursor.strftime("%Y%m%d")
        cache_path = Path(cache_dir) / f"ticks_{digest}_{day_key}.csv" if cache_dir else None
        cached = None
        if cache_path and cache_path.exists():
            cached = pd.read_csv(cache_path)
            cached = _normalize_unix_date(cached)
            if "time" in cached.columns and cached["time"].notna().any():
                if log_progress:
                    min_unix = int(pd.to_numeric(cached["time"], errors="coerce").min())
                    max_unix = int(pd.to_numeric(cached["time"], errors="coerce").max())
                    print(f"{prefix}[cache] hit {contract.symbol} ticks {bar_size} {day_cursor.date()} rows={len(cached)} range={min_unix}->{max_unix}")
                data.append(cached)
                day_cursor += timedelta(days=1)
                continue
            if log_progress:
                rows = len(cached)
                print(f"{prefix}[cache] invalid {contract.symbol} ticks {bar_size} {day_cursor.date()} rows={rows}")

        if log_progress and not use_tqdm:
            print(f"{prefix}[cache] miss {contract.symbol} ticks {bar_size} {day_cursor.date()} -> {cache_path} -> querying IB")
            if progress_bar and tqdm is None:
                print(f"{prefix}[ticks] tqdm not available; install to enable progress bars")
        day_fetch_end = day_cursor + timedelta(days=1)
        df_day = _fetch_day(day_cursor, day_fetch_end)
        if log_progress and not use_tqdm:
            print(f"{prefix}[ticks] day complete {contract.symbol} {day_cursor.date()} rows={len(df_day)}")
        if cache_path and "time" in df_day.columns and df_day["time"].notna().any():
            if "is_generated" not in df_day.columns:
                df_day = df_day.copy()
                df_day["is_generated"] = 0
            df_day.to_csv(cache_path, index=False)
        data.append(df_day)
        day_cursor += timedelta(days=1)

    if not data:
        return pd.DataFrame()
    df = pd.concat(data, ignore_index=True)
    if "time" in df.columns:
        df = df.drop_duplicates(subset=["time", "bid", "ask"]).sort_values("time")
        start_unix = int(start_date.timestamp())
        end_unix = int(end_date.timestamp())
        df = df[(df["time"] >= start_unix) & (df["time"] <= end_unix)]
    return ticks_to_bars(df, bar_size=bar_size, tz=tz)


def _parse_rth_hours(rth_hours) -> Optional[tuple]:
    if not rth_hours:
        return None
    if isinstance(rth_hours, (list, tuple)) and len(rth_hours) == 2:
        start_str, end_str = rth_hours
        start_time = datetime.strptime(start_str, "%H:%M").time()
        end_time = datetime.strptime(end_str, "%H:%M").time()
        return (start_time, end_time)
    raise ValueError(f"Invalid rth_hours: {rth_hours}")


def _build_day_grid(
    day_start: datetime,
    bar_size: str,
    tz: str,
    use_rth: int,
    rth_hours,
    rth_tz: Optional[str],
) -> pd.DatetimeIndex:
    freq = _bar_size_to_freq(bar_size)
    tz_name = rth_tz or tz or "UTC"
    tzinfo = dateutil_tz.gettz(tz_name)
    if day_start.tzinfo is None:
        day_start = day_start.replace(tzinfo=timezone.utc)
    local_start = day_start.astimezone(tzinfo)
    local_end = local_start + timedelta(days=1)
    end = local_end - pd.Timedelta(seconds=1)
    grid_local = pd.date_range(start=local_start, end=end, freq=freq)
    if use_rth and rth_hours and local_start.weekday() < 5:
        start_time, end_time = _parse_rth_hours(rth_hours)
        mask = (grid_local.time >= start_time) & (grid_local.time < end_time)
        grid_local = grid_local[mask]
    return grid_local.tz_convert("UTC")


def _synthesize_day_bars(
    day_start: datetime,
    bar_size: str,
    tz: str,
    use_rth: int,
    rth_hours,
    rth_tz: Optional[str],
    trades: pd.DataFrame,
    bidask: pd.DataFrame,
    underlying: Optional[pd.DataFrame],
    price_fill: Optional[str],
    spread_fill: Optional[str],
) -> pd.DataFrame:
    grid_utc = _build_day_grid(day_start, bar_size, tz, use_rth, rth_hours, rth_tz)
    if grid_utc.empty:
        return pd.DataFrame()
    grid_ns = grid_utc.to_numpy(dtype="int64")
    date_series = pd.Series(grid_ns // 10**9, dtype="Int64")
    max_date = pd.to_numeric(date_series, errors="coerce").max()
    if pd.notna(max_date) and max_date < 10**9 and max_date > 10**6:
        date_series = (date_series * 1000).astype("Int64")
    bars = pd.DataFrame({"date": date_series})

    if not trades.empty and "date" in trades.columns:
        trade_cols = [c for c in ("date", "open", "high", "low", "close", "volume") if c in trades.columns]
        trade_df = trades[trade_cols].rename(
            columns={
                "open": "trade_open",
                "high": "trade_high",
                "low": "trade_low",
                "close": "trade_close",
                "volume": "trade_volume",
            }
        )
        bars = bars.merge(trade_df, on="date", how="left")
    else:
        bars["trade_open"] = pd.NA
        bars["trade_high"] = pd.NA
        bars["trade_low"] = pd.NA
        bars["trade_close"] = pd.NA
        bars["trade_volume"] = pd.NA

    if not bidask.empty and "date" in bidask.columns:
        bid_cols = [c for c in ("date", "bid", "ask", "close") if c in bidask.columns]
        bid_df = bidask[bid_cols].rename(columns={"close": "bidask_mid"})
        bars = bars.merge(bid_df, on="date", how="left")
    else:
        bars["bid"] = pd.NA
        bars["ask"] = pd.NA
        bars["bidask_mid"] = pd.NA

    if underlying is not None and not underlying.empty and "date" in underlying.columns:
        under_cols = [c for c in ("date", "close") if c in underlying.columns]
        under_df = underlying[under_cols].rename(columns={"close": "under_close"})
        bars = bars.merge(under_df, on="date", how="left")
    else:
        bars["under_close"] = pd.NA

    trade_open = pd.to_numeric(bars["trade_open"], errors="coerce")
    trade_high = pd.to_numeric(bars["trade_high"], errors="coerce")
    trade_low = pd.to_numeric(bars["trade_low"], errors="coerce")
    trade_close = pd.to_numeric(bars["trade_close"], errors="coerce")
    bid = pd.to_numeric(bars["bid"], errors="coerce")
    ask = pd.to_numeric(bars["ask"], errors="coerce")
    bidask_mid = pd.to_numeric(bars["bidask_mid"], errors="coerce")
    under_close = pd.to_numeric(bars["under_close"], errors="coerce")
    raw_mask = trade_close.notna()

    if bidask_mid.isna().all() and bid.notna().any() and ask.notna().any():
        bidask_mid = (bid + ask) / 2.0

    base_price = trade_close.combine_first(bidask_mid).combine_first(under_close)
    if price_fill == "ffill":
        base_price = base_price.ffill()
    elif price_fill == "ffill_bfill":
        base_price = base_price.ffill().bfill()

    spread = ask - bid
    if spread_fill == "ffill":
        spread = spread.ffill()
    elif spread_fill == "ffill_bfill":
        spread = spread.ffill().bfill()
    median_spread = spread.median(skipna=True)
    if pd.notna(median_spread):
        spread = spread.fillna(median_spread)
    spread = spread.fillna(0.0)

    bid = bid.fillna(base_price - spread / 2.0)
    ask = ask.fillna(base_price + spread / 2.0)
    mid = base_price
    if mid.isna().any():
        mid = mid.fillna((bid + ask) / 2.0)

    bars["open"] = trade_open.where(trade_close.notna(), mid)
    bars["high"] = trade_high.where(trade_close.notna(), ask)
    bars["low"] = trade_low.where(trade_close.notna(), bid)
    bars["close"] = trade_close.where(trade_close.notna(), mid)
    bars["volume"] = pd.to_numeric(bars.get("trade_volume"), errors="coerce").fillna(0.0)
    bars["barCount"] = 1
    bars["average"] = bars["close"]
    bars["bid"] = bid
    bars["ask"] = ask
    bars["spread"] = spread
    bars["is_generated"] = (~raw_mask).astype("Int64")

    return bars[["date", "open", "high", "low", "close", "volume", "barCount", "average", "bid", "ask", "spread", "is_generated"]]


def fetch_ib_synthetic_bars_range(
    contract: Contract,
    start_date: datetime,
    end_date: datetime,
    bar_size: str,
    duration_unit: str,
    trade_what_to_show: str = "TRADES",
    bidask_what_to_show: str = "BID_ASK",
    use_ticks: bool = True,
    use_rth: int = 0,
    client_id: int = 0,
    cache_dir: Optional[str] = "ib_cache",
    log_progress: bool = True,
    tz: str = "UTC",
    debug: bool = False,
    max_ticks: int = 1000,
    underlying_spec: Optional[dict] = None,
    rth_hours=None,
    rth_tz: Optional[str] = None,
    price_fill: Optional[str] = "ffill",
    spread_fill: Optional[str] = "ffill",
    tick_timeout_s: float = 30.0,
    tick_progress_bar: bool = False,
    progress_bar: bool = False,
) -> pd.DataFrame:
    def _day_floor(dt: datetime) -> datetime:
        return dt.replace(hour=0, minute=0, second=0, microsecond=0)

    if cache_dir:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
    underlying_key = ""
    if underlying_spec:
        underlying_key = f"|under:{underlying_spec.get('symbol')}|{underlying_spec.get('secType')}|{underlying_spec.get('exchange')}|{underlying_spec.get('currency')}|{underlying_spec.get('contract_month')}"
    key = f"{contract.symbol}|{contract.secType}|{contract.exchange}|{contract.currency}|{getattr(contract,'lastTradeDateOrContractMonth','')}"
    key += f"|{bar_size}|{duration_unit}|{trade_what_to_show}|{bidask_what_to_show}|{use_ticks}|{use_rth}|{tz}|{rth_hours}|{rth_tz}|{price_fill}|{spread_fill}{underlying_key}"
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    base_prefix = f"synth:{contract.symbol}"

    data = []
    use_tqdm = bool(progress_bar and tqdm is not None)
    day_bar = None
    if use_tqdm:
        total_days = int((_day_floor(end_date) - _day_floor(start_date)).days) + 1
        day_bar = tqdm(
            desc=f"synth {contract.symbol} (days completed)",
            total=total_days,
            unit="day",
            bar_format="{l_bar}{bar:30}{r_bar} ETA={remaining}",
            ncols=80,
            dynamic_ncols=True,
        )
    day_cursor = _day_floor(start_date)
    day_end = _day_floor(end_date) + timedelta(days=1)
    while day_cursor < day_end:
        day_key = day_cursor.strftime("%Y%m%d")
        cache_path = Path(cache_dir) / f"synthetic_{digest}_{day_key}.csv" if cache_dir else None
        if cache_path and cache_path.exists():
            cached = pd.read_csv(cache_path)
            if "date" in cached.columns and cached["date"].notna().any():
                if log_progress and not use_tqdm:
                    min_unix = int(pd.to_numeric(cached["date"], errors="coerce").min())
                    max_unix = int(pd.to_numeric(cached["date"], errors="coerce").max())
                    print(f"[{base_prefix}] cache hit {bar_size} {day_cursor.date()} rows={len(cached)} range={min_unix}->{max_unix}")
                data.append(cached)
                day_cursor += timedelta(days=1)
                if day_bar is not None:
                    day_bar.update(1)
                continue
            if log_progress and not use_tqdm:
                rows = len(cached)
                print(f"[{base_prefix}] cache invalid {bar_size} {day_cursor.date()} rows={rows}")

        step_bar = None
        if use_tqdm:
            step_total = 2 + (1 if use_ticks else 1) + (1 if underlying_spec else 0) + 1
            step_bar = tqdm(
                desc=f"{base_prefix} {day_cursor.date()} (steps completed)",
                total=step_total,
                unit="step",
                leave=False,
                bar_format="{l_bar}{bar:30}{r_bar} ETA={remaining}",
                ncols=80,
                dynamic_ncols=True,
            )
        if log_progress and not use_tqdm:
            msg = f"[{base_prefix}] day start {bar_size} {day_cursor.date()}"
            print(msg)
            msg = f"[{base_prefix}] cache miss {bar_size} {day_cursor.date()} -> {cache_path} -> querying IB"
            print(msg)

        day_fetch_end = day_cursor + timedelta(days=1)
        t0 = time.monotonic()
        trades = fetch_ib_bars_range(
            contract=contract,
            start_date=day_cursor,
            end_date=day_fetch_end,
            bar_size=bar_size,
            duration_unit=duration_unit,
            what_to_show=trade_what_to_show,
            use_rth=use_rth,
            format_date=1,
            client_id=client_id,
            cache_dir=cache_dir,
            log_progress=(log_progress and not use_tqdm),
            log_prefix=f"{base_prefix}/trades",
            tz=tz,
            debug=debug,
        )
        if log_progress and not use_tqdm:
            msg = f"[{base_prefix}] trades rows={len(trades)} elapsed={time.monotonic() - t0:.2f}s"
            print(msg)
        if step_bar is not None:
            step_bar.set_postfix_str(f"step 1/{step_total} trades")
            step_bar.refresh()
        if step_bar is not None:
            step_bar.update(1)

        if use_ticks:
            if step_bar is not None:
                step_bar.set_postfix_str(f"step 2/{step_total} ticks")
                step_bar.refresh()
            t0 = time.monotonic()
            bidask = fetch_ib_ticks_range(
                contract=contract,
                start_date=day_cursor,
                end_date=day_fetch_end,
                bar_size=bar_size,
                what_to_show=bidask_what_to_show,
                use_rth=use_rth,
                client_id=client_id,
                cache_dir=cache_dir,
                log_progress=(log_progress and not use_tqdm),
                log_prefix=f"{base_prefix}/ticks",
                tz=tz,
                debug=debug,
                max_ticks=max_ticks,
                timeout_s=tick_timeout_s,
                progress_bar=tick_progress_bar,
            )
            if log_progress and not use_tqdm:
                msg = f"[{base_prefix}] ticks rows={len(bidask)} elapsed={time.monotonic() - t0:.2f}s"
                print(msg)
            if step_bar is not None:
                step_bar.update(1)
        else:
            if step_bar is not None:
                step_bar.set_postfix_str(f"step 2/{step_total} bidask")
                step_bar.refresh()
            t0 = time.monotonic()
            bidask = fetch_ib_bars_range(
                contract=contract,
                start_date=day_cursor,
                end_date=day_fetch_end,
                bar_size=bar_size,
                duration_unit=duration_unit,
                what_to_show=bidask_what_to_show,
                use_rth=use_rth,
                format_date=1,
                client_id=client_id,
                cache_dir=cache_dir,
                log_progress=(log_progress and not use_tqdm),
                log_prefix=f"{base_prefix}/bidask",
                tz=tz,
                debug=debug,
            )
            if log_progress and not use_tqdm:
                msg = f"[{base_prefix}] bidask rows={len(bidask)} elapsed={time.monotonic() - t0:.2f}s"
                print(msg)
            if step_bar is not None:
                step_bar.update(1)

        underlying = None
        if underlying_spec:
            t0 = time.monotonic()
            c_under = Contract()
            c_under.symbol = underlying_spec["symbol"]
            c_under.secType = underlying_spec.get("secType", "IND")
            c_under.exchange = underlying_spec.get("exchange", "CBOE")
            c_under.currency = underlying_spec.get("currency", "USD")
            if "contract_month" in underlying_spec:
                c_under.lastTradeDateOrContractMonth = underlying_spec["contract_month"]
            underlying = fetch_ib_bars_range(
                contract=c_under,
                start_date=day_cursor,
                end_date=day_fetch_end,
                bar_size=bar_size,
                duration_unit=duration_unit,
                what_to_show=underlying_spec.get("what_to_show", "TRADES"),
                use_rth=underlying_spec.get("use_rth", use_rth),
                format_date=1,
                client_id=client_id + 50,
                cache_dir=cache_dir,
                log_progress=(log_progress and not use_tqdm),
                log_prefix=f"{base_prefix}/under",
                tz=tz,
                debug=debug,
            )
            if log_progress and not use_tqdm:
                msg = f"[{base_prefix}] underlying rows={len(underlying)} elapsed={time.monotonic() - t0:.2f}s"
                print(msg)
            if step_bar is not None:
                step_bar.set_postfix_str(f"step 3/{step_total} underlying")
                step_bar.refresh()
            if step_bar is not None:
                step_bar.update(1)

        t0 = time.monotonic()
        synth = _synthesize_day_bars(
            day_start=day_cursor,
            bar_size=bar_size,
            tz=tz,
            use_rth=use_rth,
            rth_hours=rth_hours,
            rth_tz=rth_tz,
            trades=trades,
            bidask=bidask,
            underlying=underlying,
            price_fill=price_fill,
            spread_fill=spread_fill,
        )
        if log_progress and not use_tqdm:
            gen_count = int(pd.to_numeric(synth.get("is_generated"), errors="coerce").fillna(0).sum()) if not synth.empty else 0
            msg = f"[{base_prefix}] synth rows={len(synth)} generated={gen_count} elapsed={time.monotonic() - t0:.2f}s"
            print(msg)
        if step_bar is not None:
            step_bar.set_postfix_str(f"step {step_total}/{step_total} synth")
            step_bar.refresh()
        if step_bar is not None:
            step_bar.update(1)
            step_bar.clear()
            step_bar.close()
        if cache_path is not None and "date" in synth.columns and synth["date"].notna().any():
            synth.to_csv(cache_path, index=False)
        data.append(synth)
        if day_bar is not None:
            day_bar.update(1)
        day_cursor += timedelta(days=1)
    if day_bar is not None:
        day_bar.close()

    if not data:
        return pd.DataFrame()
    df = pd.concat(data, ignore_index=True)
    if "date" in df.columns:
        df = df.drop_duplicates(subset=["date"]).sort_values("date")
        start_unix = int(start_date.timestamp())
        end_unix = int(end_date.timestamp())
        df = df[(df["date"] >= start_unix) & (df["date"] <= end_unix)]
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
    def _normalize_bar_size(bs: str) -> str:
        s = bs.strip().lower()
        if s == "30 minutes":
            return "30 mins"
        if s == "15 minutes":
            return "15 mins"
        if s == "10 minutes":
            return "10 mins"
        if s == "5 minutes":
            return "5 mins"
        if s == "1 minute":
            return "1 min"
        if s == "2 minutes":
            return "2 mins"
        if s == "3 minutes":
            return "3 mins"
        if s == "4 minutes":
            return "4 mins"
        if s == "20 minutes":
            return "20 mins"
        return bs

    bar_size = _normalize_bar_size(bar_size)
    if getattr(contract, "secType", "").upper() == "CONTFUT":
        end_str = ""
    else:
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
    use_date_xaxis: bool = True,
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
    if use_date_xaxis:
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
        if spec.get("use_synthetic"):
            df = fetch_ib_synthetic_bars_range(
                contract=c,
                start_date=start_date,
                end_date=end_date,
                bar_size=bar_size,
                duration_unit=duration_unit,
                trade_what_to_show=spec.get("synthetic_trade_what_to_show", "TRADES"),
                bidask_what_to_show=spec.get("synthetic_bidask_what_to_show", "BID_ASK"),
                use_ticks=spec.get("synthetic_use_ticks", True),
                use_rth=spec.get("use_rth", 0),
                client_id=client_id_start + idx,
                cache_dir=spec.get("cache_dir", "ib_cache"),
                log_progress=spec.get("log_progress", True),
                tz=spec.get("tz", "UTC"),
                debug=spec.get("debug", False),
                max_ticks=spec.get("tick_max_ticks", 1000),
                tick_timeout_s=spec.get("tick_timeout_s", 30.0),
                tick_progress_bar=spec.get("synthetic_progress_bar", False),
                progress_bar=spec.get("synthetic_progress_bar", False),
                underlying_spec=spec.get("synthetic_underlying_spec"),
                rth_hours=spec.get("synthetic_rth_hours"),
                rth_tz=spec.get("synthetic_rth_tz"),
                price_fill=spec.get("synthetic_price_fill", "ffill"),
                spread_fill=spec.get("synthetic_spread_fill", "ffill"),
            )
        elif spec.get("use_ticks"):
            df = fetch_ib_ticks_range(
                contract=c,
                start_date=start_date,
                end_date=end_date,
                bar_size=bar_size,
                what_to_show=spec.get("tick_what_to_show", spec.get("what_to_show", "BID_ASK")),
                use_rth=spec.get("use_rth", 0),
                client_id=client_id_start + idx,
                cache_dir=spec.get("cache_dir", "ib_cache"),
                log_progress=spec.get("log_progress", True),
                tz=spec.get("tz", "UTC"),
                debug=spec.get("debug", False),
                max_ticks=spec.get("tick_max_ticks", 1000),
                tick_timeout_s=spec.get("tick_timeout_s", 30.0),
            )
        else:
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
        if spec.get("use_synthetic"):
            df = fetch_ib_synthetic_bars_range(
                contract=c,
                start_date=start_date,
                end_date=end_date,
                bar_size=bar_size,
                duration_unit=duration_unit,
                trade_what_to_show=spec.get("synthetic_trade_what_to_show", "TRADES"),
                bidask_what_to_show=spec.get("synthetic_bidask_what_to_show", "BID_ASK"),
                use_ticks=spec.get("synthetic_use_ticks", True),
                use_rth=spec.get("use_rth", 0),
                client_id=client_id_start + idx,
                cache_dir=spec.get("cache_dir", "ib_cache"),
                log_progress=spec.get("log_progress", True),
                tz=spec.get("tz", "UTC"),
                debug=spec.get("debug", False),
                max_ticks=spec.get("tick_max_ticks", 1000),
                tick_timeout_s=spec.get("tick_timeout_s", 30.0),
                tick_progress_bar=spec.get("synthetic_progress_bar", False),
                progress_bar=spec.get("synthetic_progress_bar", False),
                underlying_spec=spec.get("synthetic_underlying_spec"),
                rth_hours=spec.get("synthetic_rth_hours"),
                rth_tz=spec.get("synthetic_rth_tz"),
                price_fill=spec.get("synthetic_price_fill", "ffill"),
                spread_fill=spec.get("synthetic_spread_fill", "ffill"),
            )
        elif spec.get("use_ticks"):
            df = fetch_ib_ticks_range(
                contract=c,
                start_date=start_date,
                end_date=end_date,
                bar_size=bar_size,
                what_to_show=spec.get("tick_what_to_show", spec.get("what_to_show", "BID_ASK")),
                use_rth=spec.get("use_rth", 0),
                client_id=client_id_start + idx,
                cache_dir=spec.get("cache_dir", "ib_cache"),
                log_progress=spec.get("log_progress", True),
                tz=spec.get("tz", "UTC"),
                debug=spec.get("debug", False),
                max_ticks=spec.get("tick_max_ticks", 1000),
            )
        else:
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
