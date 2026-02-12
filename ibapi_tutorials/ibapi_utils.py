from typing import Iterable, Any
import warnings
from dateutil import tz as dateutil_tz
import threading
import time

from ibapi.client import EClient
from ibapi.wrapper import EWrapper


def bars_to_dataframe(bars: Iterable[Any], tz: str = "UTC", date_format: str = "unix"):
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required to build a DataFrame from IB bars") from exc

    rows = []
    for bar in bars:
        is_obj = hasattr(bar, "__dict__") or hasattr(bar, "date")
        if is_obj:
            date_val = getattr(bar, "date", None)
        else:
            date_val = bar.get("date")
        rows.append(
            {
                "date": date_val,
                "open": bar.open if is_obj else bar.get("open"),
                "high": bar.high if is_obj else bar.get("high"),
                "low": bar.low if is_obj else bar.get("low"),
                "close": bar.close if is_obj else bar.get("close"),
                "volume": bar.volume if is_obj else bar.get("volume"),
                "barCount": bar.barCount if is_obj else bar.get("barCount"),
                "average": getattr(bar, "average", None) if is_obj else bar.get("average"),
            }
        )

    df = pd.DataFrame(rows)
    if "date" in df.columns:
        date_series = df["date"]
        numeric = pd.to_numeric(date_series, errors="coerce")
        if not numeric.dropna().empty:
            max_val = numeric.max(skipna=True)
            if pd.notna(max_val) and 19000101 <= max_val <= 21001231:
                parsed = pd.to_datetime(numeric.astype("Int64").astype(str), format="%Y%m%d", errors="coerce", utc=True)
                unix_s = (parsed.astype("int64") // 10**9).astype("Int64")
            elif pd.notna(max_val) and max_val >= 10**12:
                unix_s = (numeric / 1000).astype("Int64")
            elif pd.notna(max_val) and max_val >= 10**9:
                unix_s = numeric.astype("Int64")
            elif pd.notna(max_val) and max_val >= 10**6:
                unix_s = (numeric * 1000).astype("Int64")
            else:
                unix_s = numeric.astype("Int64")

            if date_format == "unix":
                df["date"] = unix_s
            else:
                df["date"] = pd.to_datetime(unix_s, unit="s", utc=True)
        else:
            cleaned = date_series.astype(str).str.replace(r"\\s+", " ", regex=True).str.strip()
            has_tz = cleaned.str.contains(r" [A-Za-z]+/[A-Za-z_]+$", regex=True)
            if has_tz.any():
                parts = cleaned.str.rsplit(" ", n=1, expand=True)
                dt_part = parts[0]
                tz_part = parts[1]

                def _parse_row(dt_str, tz_str):
                    if not isinstance(dt_str, str) or not isinstance(tz_str, str):
                        return pd.NaT
                    try:
                        naive = pd.to_datetime(dt_str, format="%Y%m%d %H:%M:%S", errors="coerce")
                        if pd.isna(naive):
                            return pd.NaT
                        zone = dateutil_tz.gettz(tz_str)
                        if zone is None:
                            return pd.NaT
                        localized = naive.tz_localize(zone)
                        return localized.tz_convert("UTC")
                    except Exception:
                        return pd.NaT

                parsed = pd.Series([_parse_row(d, z) for d, z in zip(dt_part, tz_part)], index=cleaned.index)
            else:
                parsed = pd.to_datetime(cleaned, errors="coerce", utc=True, format="%Y%m%d %H:%M:%S")
                if parsed.isna().all():
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        parsed = pd.to_datetime(cleaned, errors="coerce", utc=True, format="mixed")

            if date_format == "unix":
                unix = pd.Series(pd.NA, index=parsed.index, dtype="Int64")
                valid = parsed.notna()
                unix.loc[valid] = (parsed[valid].astype("int64") // 10**9).astype("Int64")
                df["date"] = unix
            else:
                df["date"] = parsed
        if date_format != "unix" and tz and tz != "UTC":
            df["date"] = df["date"].dt.tz_convert(tz)
    return df


_ib_session = None
_ib_session_lock = threading.Lock()


class _IbSession(EWrapper, EClient):
    def __init__(self):
        EClient.__init__(self, self)
        self._ready = threading.Event()
        self._host = None
        self._port = None
        self._client_id = None
        self._thread = None
        self._next_req_id = None
        self._req_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._req_state = {}

    def connect_and_start(self, host: str, port: int, client_id: int, timeout_s: float):
        if self.isConnected():
            if self._host == host and self._port == port:
                return
            self.disconnect()
        self._ready.clear()
        self._req_state = {}
        self._next_req_id = None
        self._host = host
        self._port = port
        self._client_id = client_id
        self.connect(host, port, client_id)
        self._thread = threading.Thread(target=self.run, daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout_s):
            self.disconnect()
            raise TimeoutError("Timed out waiting for nextValidId")

    def nextValidId(self, orderId):
        if self._next_req_id is None:
            self._next_req_id = orderId
        self._ready.set()

    def _new_state(self, kind: str):
        with self._state_lock:
            if self._next_req_id is None:
                raise RuntimeError("IB session is not ready.")
            req_id = self._next_req_id
            self._next_req_id += 1
            state = {
                "kind": kind,
                "event": threading.Event(),
                "data": [],
                "errors": [],
                "error": None,
            }
            self._req_state[req_id] = state
            return req_id, state

    def _get_state(self, req_id):
        with self._state_lock:
            return self._req_state.get(req_id)

    def _finish_state(self, req_id):
        state = self._get_state(req_id)
        if state:
            state["event"].set()

    def _pop_state(self, req_id):
        with self._state_lock:
            return self._req_state.pop(req_id, None)

    def error(self, reqId, errorTime, errorCode, errorMsg, advancedOrderRejectJson=""):
        state = self._get_state(reqId)
        if state is None:
            return
        state["errors"].append((reqId, errorCode, errorMsg))
        if errorCode in (2104, 2106, 2158):
            return
        if errorCode == 162:
            state["event"].set()
            return
        state["error"] = RuntimeError(f"IB error {errorCode}: {errorMsg}")
        state["event"].set()

    def historicalData(self, reqId, bar):
        state = self._get_state(reqId)
        if state and state["kind"] == "hist_data":
            state["data"].append(bar)

    def historicalDataEnd(self, reqId, start, end):
        self._finish_state(reqId)

    def historicalTicks(self, reqId, ticks, done):
        state = self._get_state(reqId)
        if state and state["kind"] == "hist_ticks":
            for tick in ticks:
                state["data"].append(
                    {
                        "time": tick.time,
                        "price": tick.price,
                        "size": tick.size,
                    }
                )
            if done:
                self._finish_state(reqId)

    def historicalTicksBidAsk(self, reqId, ticks, done):
        state = self._get_state(reqId)
        if state and state["kind"] == "hist_ticks":
            for tick in ticks:
                mask_val = getattr(tick, "mask", None)
                state["data"].append(
                    {
                        "time": tick.time,
                        "bid": tick.priceBid,
                        "ask": tick.priceAsk,
                        "bid_size": tick.sizeBid,
                        "ask_size": tick.sizeAsk,
                        "mask": mask_val,
                    }
                )
            if done:
                self._finish_state(reqId)

    def historicalTicksLast(self, reqId, ticks, done):
        state = self._get_state(reqId)
        if state and state["kind"] == "hist_ticks":
            for tick in ticks:
                state["data"].append(
                    {
                        "time": tick.time,
                        "price": tick.price,
                        "size": tick.size,
                        "exchange": tick.exchange,
                        "special_conditions": tick.specialConditions,
                    }
                )
            if done:
                self._finish_state(reqId)

    def contractDetails(self, reqId, contractDetails):
        state = self._get_state(reqId)
        if state and state["kind"] == "contract_details":
            state["data"].append(contractDetails)

    def contractDetailsEnd(self, reqId):
        self._finish_state(reqId)

    def symbolSamples(self, reqId, contractDescriptions):
        state = self._get_state(reqId)
        if state and state["kind"] == "matching_symbols":
            state["data"].extend(contractDescriptions)
            self._finish_state(reqId)

    def request_hist_data(
        self,
        contract,
        end_datetime: str,
        duration: str,
        bar_size: str,
        what_to_show: str,
        use_rth: int,
        format_date: int,
        keep_up_to_date: bool,
        timeout_s: float,
    ):
        with self._req_lock:
            req_id, state = self._new_state("hist_data")
            self.reqHistoricalData(
                req_id,
                contract,
                end_datetime,
                duration,
                bar_size,
                what_to_show,
                use_rth,
                format_date,
                keep_up_to_date,
                [],
            )
            if not state["event"].wait(timeout_s):
                self.cancelHistoricalData(req_id)
                self.disconnect()
                self._pop_state(req_id)
                raise TimeoutError("Timed out waiting for historical data")
            if state["error"]:
                self._pop_state(req_id)
                raise state["error"]
            self._pop_state(req_id)
            return list(state["data"])

    def request_hist_ticks(
        self,
        contract,
        start_str: str,
        end_str: str,
        max_ticks: int,
        what_to_show: str,
        use_rth: int,
        timeout_s: float,
    ):
        with self._req_lock:
            req_id, state = self._new_state("hist_ticks")
            self.reqHistoricalTicks(
                req_id,
                contract,
                start_str,
                end_str,
                max_ticks,
                what_to_show,
                use_rth,
                False,
                [],
            )
            if not state["event"].wait(timeout_s):
                self.disconnect()
                self._pop_state(req_id)
                raise TimeoutError("Timed out waiting for historical ticks")
            if state["error"]:
                self._pop_state(req_id)
                raise state["error"]
            self._pop_state(req_id)
            return list(state["data"])

    def request_contract_details(self, contract, timeout_s: float):
        with self._req_lock:
            req_id, state = self._new_state("contract_details")
            self.reqContractDetails(req_id, contract)
            if not state["event"].wait(timeout_s):
                self.disconnect()
                self._pop_state(req_id)
                raise TimeoutError("Timed out waiting for contract details")
            if state["error"]:
                self._pop_state(req_id)
                raise state["error"]
            self._pop_state(req_id)
            return list(state["data"]), list(state["errors"])

    def request_matching_symbols(self, pattern: str, timeout_s: float):
        with self._req_lock:
            req_id, state = self._new_state("matching_symbols")
            self.reqMatchingSymbols(req_id, pattern)
            if not state["event"].wait(timeout_s):
                self.disconnect()
                self._pop_state(req_id)
                raise TimeoutError("Timed out waiting for matching symbols")
            if state["error"]:
                self._pop_state(req_id)
                raise state["error"]
            self._pop_state(req_id)
            return list(state["data"]), list(state["errors"])


def fetch_historical_dataframe(
    contract,
    end_datetime: str,
    duration: str,
    bar_size: str,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 0,
    what_to_show: str = "TRADES",
    use_rth: int = 0,
    format_date: int = 2,
    keep_up_to_date: bool = False,
    tz: str = "UTC",
    date_format: str = "unix",
    timeout_s: float = 30.0,
    debug: bool = False,
):
    """
    Fetch historical bars and return a pandas DataFrame.

    Required:
        contract: ibapi.contract.Contract
        end_datetime: IB end datetime string. Accepts:
            - "YYYYMMDD-HH:MM:SS" (UTC)
            - "YYYYMMDD HH:MM:SS TZ" (e.g., "20260114 11:00:00 US/Eastern")
        duration: IB duration string, integer + unit:
            - unit: "S" | "D" | "W" | "M" | "Y"
            - example: "7200 S", "5 D", "1 W"
        bar_size: IB bar size setting, one of:
            - "1 secs", "5 secs", "10 secs", "15 secs", "30 secs"
            - "1 min", "2 mins", "3 mins", "5 mins", "10 mins", "15 mins", "20 mins", "30 mins"
            - "1 hour", "2 hours", "3 hours", "4 hours", "8 hours"
            - "1 day", "1 week", "1 month"

    Optional:
        what_to_show: "TRADES", "MIDPOINT", "BID", "ASK", "BID_ASK", "HISTORICAL_VOLATILITY",
            "OPTION_IMPLIED_VOLATILITY", "FEE_RATE", "SCHEDULE"
        use_rth: 0 (all data) or 1 (regular trading hours only)
        format_date: 1 (string) or 2 (epoch seconds)
        keep_up_to_date: True/False for streaming updates
        tz: output timezone for DataFrame date column (ignored when date_format="unix")
        date_format: "unix" (epoch seconds) or "datetime" (timezone-aware)
        timeout_s: max wait for response
    """
    with _ib_session_lock:
        global _ib_session
        if _ib_session is None:
            _ib_session = _IbSession()
        session = _ib_session

    session.connect_and_start(host, port, client_id, timeout_s)
    bars = session.request_hist_data(
        contract=contract,
        end_datetime=end_datetime,
        duration=duration,
        bar_size=bar_size,
        what_to_show=what_to_show,
        use_rth=use_rth,
        format_date=format_date,
        keep_up_to_date=keep_up_to_date,
        timeout_s=timeout_s,
    )

    return bars_to_dataframe(bars, tz=tz, date_format=date_format)


def fetch_historical_ticks_dataframe(
    contract,
    start_datetime,
    end_datetime,
    what_to_show: str = "BID_ASK",
    use_rth: int = 0,
    max_ticks: int = 1000,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 0,
    tz: str = "UTC",
    timeout_s: float = 30.0,
    debug: bool = False,
):
    def _fmt_dt(dt_val):
        if hasattr(dt_val, "tzinfo") and dt_val.tzinfo is not None:
            dt_val = dt_val.astimezone(dateutil_tz.UTC)
        return dt_val.strftime("%Y%m%d-%H:%M:%S")

    start_str = _fmt_dt(start_datetime) if start_datetime else ""
    end_str = _fmt_dt(end_datetime) if end_datetime else ""

    with _ib_session_lock:
        global _ib_session
        if _ib_session is None:
            _ib_session = _IbSession()
        session = _ib_session

    session.connect_and_start(host, port, client_id, timeout_s)
    ticks = session.request_hist_ticks(
        contract=contract,
        start_str=start_str,
        end_str=end_str,
        max_ticks=max_ticks,
        what_to_show=what_to_show,
        use_rth=use_rth,
        timeout_s=timeout_s,
    )

    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError("pandas is required to build a DataFrame from IB ticks") from exc

    df = pd.DataFrame(ticks)
    if "time" in df.columns:
        df["time"] = pd.to_numeric(df["time"], errors="coerce").astype("Int64")
    return df


def fetch_contract_details(
    contract,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 0,
    timeout_s: float = 10.0,
):
    with _ib_session_lock:
        global _ib_session
        if _ib_session is None:
            _ib_session = _IbSession()
        session = _ib_session

    session.connect_and_start(host, port, client_id, timeout_s)
    details, errors = session.request_contract_details(contract, timeout_s=timeout_s)

    return details, errors


def debug_contract_details(
    contract,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 0,
    timeout_s: float = 10.0,
):
    details, errors = fetch_contract_details(
        contract=contract,
        host=host,
        port=port,
        client_id=client_id,
        timeout_s=timeout_s,
    )
    print("Contract request:")
    print(
        "  symbol=",
        contract.symbol,
        "secType=",
        contract.secType,
        "exchange=",
        contract.exchange,
        "currency=",
        contract.currency,
        "lastTradeDateOrContractMonth=",
        getattr(contract, "lastTradeDateOrContractMonth", None),
        "localSymbol=",
        getattr(contract, "localSymbol", None),
    )
    print(f"Contract details count: {len(details)}")
    if errors:
        print("Errors:")
        for req_id, code, msg in errors:
            print(f"  reqId={req_id} code={code} msg={msg}")
    for d in details[:3]:
        print("  conId:", d.contract.conId, "localSymbol:", d.contract.localSymbol, "exchange:", d.contract.exchange)


def fetch_matching_symbols(
    pattern: str,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 0,
    timeout_s: float = 10.0,
):
    with _ib_session_lock:
        global _ib_session
        if _ib_session is None:
            _ib_session = _IbSession()
        session = _ib_session

    session.connect_and_start(host, port, client_id, timeout_s)
    samples, errors = session.request_matching_symbols(pattern, timeout_s=timeout_s)

    return samples, errors


def debug_matching_symbols(pattern: str, host: str = "127.0.0.1", port: int = 7497, client_id: int = 0, timeout_s: float = 10.0):
    samples, errors = fetch_matching_symbols(pattern, host=host, port=port, client_id=client_id, timeout_s=timeout_s)
    print(f"Matching symbols for '{pattern}': {len(samples)}")
    if errors:
        print("Errors:")
        for req_id, code, msg in errors:
            print(f"  reqId={req_id} code={code} msg={msg}")
    for s in samples[:5]:
        c = s.contract
        print("  symbol:", c.symbol, "secType:", c.secType, "exchange:", c.exchange, "currency:", c.currency)


def debug_contract_candidates(
    contracts,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 0,
    timeout_s: float = 10.0,
):
    for idx, c in enumerate(contracts, start=1):
        print(f"\nCandidate {idx}")
        try:
            debug_contract_details(
                c,
                host=host,
                port=port,
                client_id=client_id + idx - 1,
                timeout_s=timeout_s,
            )
        except Exception as exc:
            print(f"  debug failed: {exc}")

def get_data(self, symbol, sectype, exchange, currency, tradedate, duration="14400 S", bar_size="5 mins"):
    """
    symbol: 
    "ES" or "MES" SP500, "ZN" 10y US Treasuries, "VX" equity volatility, "JPY" yen, "GC" or "MGC" gold, "CL" or "MCL" oil, "HG" copper, "ZC" corn, "LE" cattle, "MBT" bitcoin

    sectype:
    "STK" stock, "FUT" fut, "OPT" option, ...

    exchange:
    "CME" for futures, "CBOE" for options

    currency:
    "JPY" for yen, "USD" for dollar

    tradedate:
    "202603" for March 2026, "20260310" for March 10 2026
    """
    contract = Contract()
    if(sectype == "FUT"):
        contract.symbol = symbol
        contract.secType = sectype
        contract.exchange = exchange
        contract.currency = currency
        contract.lastTradeDateOrContractMonth = tradedate

    df = fetch_historical_dataframe(
        contract=es,
        end_datetime="20260114-16:00:00",
        duration=duration,
        bar_size=bar_size,
        what_to_show="TRADES",
        use_rth=0,
        format_date=2,
        tz="US/Eastern",
        date_format="unix",
        timeout_s=5.0,
    )

    return df


if __name__ == "__main__":
    from ibapi.contract import Contract

    es = Contract()
    es.symbol = "ES"
    es.secType = "FUT"
    es.exchange = "CME"
    es.currency = "USD"
    es.lastTradeDateOrContractMonth = "202603"

    df = fetch_historical_dataframe(
        contract=es,
        end_datetime="20260114-16:00:00",
        duration="14400 S",
        bar_size="5 mins",
        what_to_show="TRADES",
        use_rth=0,
        format_date=2,
        tz="US/Eastern",
        date_format="unix",
        timeout_s=30.0,
    )

    import os
    os.system('clear')

    print(df.head(20))
    if df.empty:
        raise RuntimeError("No historical data returned for ES test.")
