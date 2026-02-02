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
    class _HistDataApp(EWrapper, EClient):
        def __init__(self):
            EClient.__init__(self, self)
            self._ready = threading.Event()
            self._done = threading.Event()
            self._bars = []
            self._error = None
            self._errors = []
            self._req_id = None

        def nextValidId(self, orderId):
            self._req_id = orderId
            self._ready.set()

        def error(self, reqId, errorTime, errorCode, errorMsg, advancedOrderRejectJson=""):
            self._errors.append((reqId, errorCode, errorMsg))
            if self._error is None and errorCode not in (2104, 2106, 2158):
                self._error = RuntimeError(f"IB error {errorCode}: {errorMsg}")
                self._done.set()

        def historicalData(self, reqId, bar):
            if reqId == self._req_id:
                '''if debug:
                    try:
                        print("bar.date:", bar.date)
                    except Exception:
                        pass'''
                self._bars.append(bar)

        def historicalDataEnd(self, reqId, start, end):
            if reqId == self._req_id:
                self._done.set()

    app = _HistDataApp()
    app.connect(host, port, client_id)
    thread = threading.Thread(target=app.run, daemon=True)
    thread.start()

    if not app._ready.wait(timeout_s):
        app.disconnect()
        raise TimeoutError("Timed out waiting for nextValidId")

    app.reqHistoricalData(
        app._req_id,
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

    if not app._done.wait(timeout_s):
        app.cancelHistoricalData(app._req_id)
        app.disconnect()
        raise TimeoutError("Timed out waiting for historical data")

    app.disconnect()
    if app._error:
        raise app._error

    return bars_to_dataframe(app._bars, tz=tz, date_format=date_format)


def fetch_contract_details(
    contract,
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 0,
    timeout_s: float = 10.0,
):
    class _ContractDetailsApp(EWrapper, EClient):
        def __init__(self):
            EClient.__init__(self, self)
            self._ready = threading.Event()
            self._done = threading.Event()
            self._details = []
            self._error = None
            self._errors = []
            self._req_id = None

        def nextValidId(self, orderId):
            self._req_id = orderId
            self._ready.set()

        def error(self, reqId, errorTime, errorCode, errorMsg, advancedOrderRejectJson=""):
            self._errors.append((reqId, errorCode, errorMsg))
            if self._error is None and errorCode not in (2104, 2106, 2158):
                self._error = RuntimeError(f"IB error {errorCode}: {errorMsg}")
                self._done.set()

        def contractDetails(self, reqId, contractDetails):
            if reqId == self._req_id:
                self._details.append(contractDetails)

        def contractDetailsEnd(self, reqId):
            if reqId == self._req_id:
                self._done.set()

    app = _ContractDetailsApp()
    app.connect(host, port, client_id)
    thread = threading.Thread(target=app.run, daemon=True)
    thread.start()

    if not app._ready.wait(timeout_s):
        app.disconnect()
        raise TimeoutError("Timed out waiting for nextValidId")

    app.reqContractDetails(app._req_id, contract)

    if not app._done.wait(timeout_s):
        app.disconnect()
        raise TimeoutError("Timed out waiting for contract details")

    app.disconnect()
    '''if app._error:
        raise app._error'''

    return app._details, app._errors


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
    class _MatchingSymbolsApp(EWrapper, EClient):
        def __init__(self):
            EClient.__init__(self, self)
            self._ready = threading.Event()
            self._done = threading.Event()
            self._samples = []
            self._error = None
            self._errors = []
            self._req_id = None

        def nextValidId(self, orderId):
            self._req_id = orderId
            self._ready.set()

        def error(self, reqId, errorTime, errorCode, errorMsg, advancedOrderRejectJson=""):
            self._errors.append((reqId, errorCode, errorMsg))
            if self._error is None and errorCode not in (2104, 2106, 2158):
                self._error = RuntimeError(f"IB error {errorCode}: {errorMsg}")
                self._done.set()

        def symbolSamples(self, reqId, contractDescriptions):
            if reqId == self._req_id:
                self._samples.extend(contractDescriptions)
                self._done.set()

    app = _MatchingSymbolsApp()
    app.connect(host, port, client_id)
    thread = threading.Thread(target=app.run, daemon=True)
    thread.start()

    if not app._ready.wait(timeout_s):
        app.disconnect()
        raise TimeoutError("Timed out waiting for nextValidId")

    app.reqMatchingSymbols(app._req_id, pattern)

    if not app._done.wait(timeout_s):
        app.disconnect()
        raise TimeoutError("Timed out waiting for matching symbols")

    app.disconnect()
    if app._error:
        raise app._error

    return app._samples, app._errors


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
