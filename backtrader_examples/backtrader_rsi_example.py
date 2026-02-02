"""Backtrader + IBAPI example: RSI-based fractional allocation for ES (S&P 500 futures).

Flow:
1) Use ibapi to pull daily historical data for 2025.
2) Write the bars to a CSV.
3) Feed the CSV into Backtrader for the RSI allocation test.
"""

import datetime as dt
import json
import threading
import urllib.parse
import urllib.request

from typing import List

import backtrader as bt
import matplotlib.pyplot as plt
from ibapi.client import EClient
from ibapi.wrapper import EWrapper
from ibapi.contract import Contract


HOST = "127.0.0.1"
PORT = 7497  # TWS Paper
CLIENT_ID = 35

FROMDATE = dt.datetime(2021, 5, 3)
TODATE = dt.datetime(2025, 12, 31)

# Only trade inside this window. Historical data may include more bars.
TRADE_START = FROMDATE.date()
TRADE_END = TODATE.date()

RSI_PERIOD = 24
RSI_LOW = 10.0
RSI_HIGH = 90.0
BUY_SPEED = 2
SELL_SPEED = 2

DATA_CSV = "backtrader_examples/es_2025_daily.csv"
SOFR_API = "https://markets.newyorkfed.org/api/rates/secured/sofr/search.json"


class IBKRHistoryApp(EWrapper, EClient):
    def __init__(self):
        EClient.__init__(self, self)
        self._next_id_event = threading.Event()
        self._next_id = None
        self._hist_events = {}
        self._bars = {}
        self._req_to_symbol = {}

    def nextValidId(self, orderId):
        self._next_id = orderId
        self._next_id_event.set()

    def nextId(self):
        if self._next_id is None:
            raise RuntimeError("nextValidId not received")
        self._next_id += 1
        return self._next_id

    def error(self, reqId, errorTime, errorCode, errorMsg, advancedOrderRejectJson=""):
        print(f"Error. reqId={reqId} time={errorTime} code={errorCode} msg={errorMsg}")
        if advancedOrderRejectJson:
            print(f"AdvancedOrderRejectJson={advancedOrderRejectJson}")

    def historicalData(self, reqId, bar):
        symbol = self._req_to_symbol.get(reqId, "UNKNOWN")
        self._bars.setdefault(symbol, []).append(bar)

    def historicalDataEnd(self, reqId, start, end):
        evt = self._hist_events.get(reqId)
        if evt:
            evt.set()


class RSIAllocStrategy(bt.Strategy):
    params = dict(log=True, sofr_series=None, default_allocation=1.0)

    def __init__(self):
        self.rsi = bt.indicators.RSI(self.data, period=RSI_PERIOD)
        self._equity = []
        self._sofr_dates = sorted(self.p.sofr_series.keys()) if self.p.sofr_series else []
        self._last_date = None

    def _target_weight_from_rsi(self, rsi_value):
        # As RSI moves down, increase allocation velocity; as RSI moves up, reduce it.
        # Convert RSI into a normalized velocity in [-1, 1] relative to midpoint.
        if rsi_value is None:
            return 1
        mid = (RSI_HIGH + RSI_LOW) / 2.0
        half_range = (RSI_HIGH - RSI_LOW) / 2.0
        if half_range <= 0:
            return 0.0
        velocity = (mid - rsi_value) / half_range
        if velocity > 1.0:
            return 1.0
        if velocity < -1.0:
            return -1.0
        return velocity

    def next(self):
        d = self.data.datetime.date(0)
        if d < TRADE_START or d > TRADE_END:
            return
        # Apply risk-free interest to unallocated cash since the prior bar (incl. weekends).
        if self._sofr_dates and self._last_date is not None:
            delta_days = (d - self._last_date).days
            if delta_days > 0:
                rf = _sofr_for_date(self._last_date, self._sofr_dates, self.p.sofr_series)
                self.broker.add_cash(self.broker.getcash() * (rf / 360.0) * delta_days)
        if self.p.log:
            self._equity.append((d, self.broker.getvalue()))
        if len(self) < RSI_PERIOD:
            # No RSI yet: use a flat allocation.
            self.order_target_percent(target=self.p.default_allocation)
            self._last_date = d
            return

        # Move allocation by velocity rather than setting a flat target.
        velocity = self._target_weight_from_rsi(self.rsi[0])
        current_w = self.getposition(self.data).size * self.data.close[0] / self.broker.getvalue()
        step = BUY_SPEED if velocity > 0 else SELL_SPEED
        target_w = current_w + velocity * step
        if target_w > 1.0:
            target_w = 1.0
        if target_w < 0.0:
            target_w = 0.0
        self.order_target_percent(target=target_w)
        self._last_date = d

    def prenext(self):
        # Ensure we run before RSI has enough data.
        self.next()

    def notify_order(self, order):
        if not self.p.log:
            return
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status in [order.Completed]:
            side = "BUY" if order.isbuy() else "SELL"
            dt = self.data.datetime.date(0)
            '''print(
                f"ORDER {dt} {side} size={order.executed.size} "
                f"price={order.executed.price:.2f} value={order.executed.value:.2f}"
            )'''
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            dt = self.data.datetime.date(0)
            print(f"ORDER {dt} {order.getstatusname()}")

    def notify_trade(self, trade):
        if not self.p.log:
            return
        if trade.isclosed:
            dt = self.data.datetime.date(0)
            print(
                f"TRADE {dt} pnl={trade.pnl:.2f} pnlcomm={trade.pnlcomm:.2f}"
            )


class BuyHoldStrategy(bt.Strategy):
    params = dict(log=True, sofr_series=None)

    def __init__(self):
        self._ordered = False
        self._equity = []
        self._sofr_dates = sorted(self.p.sofr_series.keys()) if self.p.sofr_series else []
        self._last_date = None

    def next(self):
        d = self.data.datetime.date(0)
        if d < TRADE_START or d > TRADE_END:
            return
        if self._sofr_dates and self._last_date is not None:
            delta_days = (d - self._last_date).days
            if delta_days > 0:
                rf = _sofr_for_date(self._last_date, self._sofr_dates, self.p.sofr_series)
                self.broker.add_cash(self.broker.getcash() * (rf / 360.0) * delta_days)
        if self.p.log:
            self._equity.append((d, self.broker.getvalue()))
        if not self._ordered:
            self.order_target_percent(target=1.0)
            self._ordered = True
        self._last_date = d

    def notify_order(self, order):
        if not self.p.log:
            return
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status in [order.Completed]:
            side = "BUY" if order.isbuy() else "SELL"
            dt = self.data.datetime.date(0)
            print(
                f"ORDER {dt} {side} size={order.executed.size} "
                f"price={order.executed.price:.2f} value={order.executed.value:.2f}"
            )
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            dt = self.data.datetime.date(0)
            print(f"ORDER {dt} {order.getstatusname()}")


class TemplateStrategy(bt.Strategy):
    """
    Copy this class and fill in your own logic.
    - Uses the same SOFR cash-interest handling as other strategies.
    - Call order_target_percent(...) with your desired allocation.
    """
    params = dict(log=True, sofr_series=None)

    def __init__(self):
        self._equity = []
        self._sofr_dates = sorted(self.p.sofr_series.keys()) if self.p.sofr_series else []
        self._last_date = None

    def next(self):
        d = self.data.datetime.date(0)
        if d < TRADE_START or d > TRADE_END:
            return
        if self._sofr_dates and self._last_date is not None:
            delta_days = (d - self._last_date).days
            if delta_days > 0:
                rf = _sofr_for_date(self._last_date, self._sofr_dates, self.p.sofr_series)
                self.broker.add_cash(self.broker.getcash() * (rf / 360.0) * delta_days)
        if self.p.log:
            self._equity.append((d, self.broker.getvalue()))

        # TODO: implement your allocation logic here
        # Example: self.order_target_percent(target=0.0)

        self._last_date = d


def fetch_histories(tickers, start_date, end_date):
    # Unified fetcher for IBKR symbols and SOFR.
    # Use ticker "SOFR" to fetch the risk-free series.
    app = IBKRHistoryApp()
    app.connect(HOST, PORT, CLIENT_ID)
    threading.Thread(target=app.run, daemon=True).start()

    if not app._next_id_event.wait(timeout=5):
        raise RuntimeError("Timed out waiting for nextValidId")

    ibkr_symbols = [t for t in tickers if t != "SOFR"]
    for symbol in ibkr_symbols:
        c = Contract()
        c.symbol = symbol
        c.secType = "CONTFUT"
        c.exchange = "CME"
        c.currency = "USD"

        # IBKR does not allow endDateTime for CONTFUT; use empty end and filter later.
        end_dt = ""
        duration = "2 Y"
        bar_size = "1 day"

        req_id = app.nextId()
        app._req_to_symbol[req_id] = symbol
        app._hist_events[req_id] = threading.Event()
        app.reqHistoricalData(
            req_id,
            c,
            end_dt,
            duration,
            bar_size,
            "TRADES",
            1,
            1,
            False,
            [],
        )

    for req_id in app._hist_events:
        if not app._hist_events[req_id].wait(timeout=30):
            raise RuntimeError("Timed out waiting for historical data")

    app.disconnect()

    # Write CSV per symbol with headers: Date,Open,High,Low,Close,Volume
    for symbol, bars in app._bars.items():
        csv_name = f"{symbol.lower()}_2025_daily.csv"
        if symbol == "ES":
            csv_name = DATA_CSV
        with open(csv_name, "w", encoding="ascii") as f:
            f.write("Date,Open,High,Low,Close,Volume\n")
            for bar in bars:
                # bar.date is YYYYMMDD for daily bars
                date_str = bar.date
                if len(date_str) == 8:
                    date_str = f"{date_str[0:4]}-{date_str[4:6]}-{date_str[6:8]}"
                f.write(
                    f"{date_str},{bar.open},{bar.high},{bar.low},{bar.close},{bar.volume}\n"
                )

    histories = {"ibkr_bars": app._bars}
    if "SOFR" in tickers:
        # Fetch SOFR from NY Fed Markets Data API.
        # Returns dict[date] = rate as decimal (e.g., 0.0525 for 5.25%).
        params = {
            "startDate": start_date.strftime("%Y-%m-%d"),
            "endDate": end_date.strftime("%Y-%m-%d"),
        }
        url = f"{SOFR_API}?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(url, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        # NY Fed API uses "refRates" with "effectiveDate" and "percentRate".
        rates = []
        for key in ("refRates", "rates", "results"):
            if isinstance(data, dict) and key in data and isinstance(data[key], list):
                rates = data[key]
                break
        if not rates and isinstance(data, list):
            rates = data

        if not rates:
            raise RuntimeError("SOFR response did not contain rates list")

        sofr = {}
        for row in rates:
            if not isinstance(row, dict):
                continue
            date_str = row.get("effectiveDate") or row.get("effective_date")
            rate_str = row.get("percentRate") or row.get("percent_rate")
            if not date_str or rate_str is None:
                continue
            try:
                d = dt.datetime.strptime(date_str, "%Y-%m-%d").date()
            except ValueError:
                continue
            rate = float(rate_str) / 100.0
            sofr[d] = rate

        if not sofr:
            raise RuntimeError("SOFR parsing produced no data")

        histories["SOFR"] = sofr
    return histories


def compute_excess_sharpe(equity_curve, sofr_series):
    # Compute daily excess returns using SOFR (ACT/360).
    # Carry forward the last available SOFR for non-business days.
    if len(equity_curve) < 2:
        return None

    # Build a sorted list of available SOFR dates for forward-fill.
    sofr_dates = sorted(sofr_series.keys())
    if not sofr_dates:
        return None

    def sofr_for_date(d):
        # Find most recent SOFR on or before d.
        idx = None
        for i in range(len(sofr_dates) - 1, -1, -1):
            if sofr_dates[i] <= d:
                idx = i
                break
        if idx is None:
            return sofr_series[sofr_dates[0]]
        return sofr_series[sofr_dates[idx]]

    excess = []
    for i in range(1, len(equity_curve)):
        d, eq = equity_curve[i]
        _, prev = equity_curve[i - 1]
        if prev <= 0:
            continue
        daily_ret = (eq / prev) - 1.0
        rf = sofr_for_date(d)
        rf_daily = rf / 360.0
        excess.append(daily_ret - rf_daily)

    if len(excess) < 2:
        return None

    mean = sum(excess) / len(excess)
    var = sum((x - mean) ** 2 for x in excess) / (len(excess) - 1)
    std = var ** 0.5
    if std == 0:
        return None
    return mean / std * (252 ** 0.5)


def _sofr_for_date(d, sofr_dates, sofr_series):
    # Find most recent SOFR on or before d (forward-fill).
    for i in range(len(sofr_dates) - 1, -1, -1):
        if sofr_dates[i] <= d:
            return sofr_series[sofr_dates[i]]
    return sofr_series[sofr_dates[0]]


def main(tickers: List):
    histories = fetch_histories(tickers, FROMDATE.date(), TODATE.date())
    sofr_series = histories.get("SOFR", {})

    def run_backtest(strategy_cls, equity_csv):
        cerebro = bt.Cerebro()
        cerebro.addstrategy(strategy_cls, sofr_series=sofr_series)
        # Execute orders on the close so cash remainder earns interest after allocation.
        cerebro.broker.set_coc(True)

        # Analyzers for performance stats
        cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name="sharpe")
        cerebro.addanalyzer(bt.analyzers.DrawDown, _name="drawdown")
        cerebro.addanalyzer(bt.analyzers.Returns, _name="returns")

        data = bt.feeds.GenericCSVData(
            dataname=DATA_CSV,
            dtformat="%Y-%m-%d",
            datetime=0,
            open=1,
            high=2,
            low=3,
            close=4,
            volume=5,
            openinterest=-1,
        )
        cerebro.adddata(data)

        cerebro.broker.setcash(100000.0)
        results = cerebro.run()
        strat = results[0]

        sharpe = strat.analyzers.sharpe.get_analysis()
        drawdown = strat.analyzers.drawdown.get_analysis()
        returns = strat.analyzers.returns.get_analysis()

        # Write equity curve to CSV
        with open(equity_csv, "w", encoding="ascii") as f:
            f.write("Date,Equity\n")
            for d, v in strat._equity:
                f.write(f"{d},{v}\n")

        return {
            "final_equity": cerebro.broker.getvalue(),
            "sharpe": sharpe.get("sharperatio"),
            "max_drawdown": drawdown.get("max", {}).get("drawdown"),
            "total_return": returns.get("rtot"),
            "equity_curve": strat._equity,
            "sofr_sharpe": compute_excess_sharpe(strat._equity, sofr_series),
        }

    print("=== RSI Allocation Strategy ===")
    rsi_stats = run_backtest(RSIAllocStrategy, "equity_curve_rsi.csv")
    print(f"Final equity: {rsi_stats['final_equity']:.2f}")
    print(f"Sharpe: {rsi_stats['sharpe']}")
    print(f"Sharpe (excess vs SOFR): {rsi_stats['sofr_sharpe']}")
    print(f"Max Drawdown: {rsi_stats['max_drawdown']}")
    print(f"Total Return: {rsi_stats['total_return']}")

    print("=== Buy & Hold Strategy ===")
    bh_stats = run_backtest(BuyHoldStrategy, "equity_curve_buyhold.csv")
    print(f"Final equity: {bh_stats['final_equity']:.2f}")
    print(f"Sharpe: {bh_stats['sharpe']}")
    print(f"Sharpe (excess vs SOFR): {bh_stats['sofr_sharpe']}")
    print(f"Max Drawdown: {bh_stats['max_drawdown']}")
    print(f"Total Return: {bh_stats['total_return']}")

    # Plot equity curves
    rsi_dates = [d for d, _ in rsi_stats["equity_curve"]]
    rsi_vals = [v for _, v in rsi_stats["equity_curve"]]
    bh_dates = [d for d, _ in bh_stats["equity_curve"]]
    bh_vals = [v for _, v in bh_stats["equity_curve"]]

    plt.figure(figsize=(10, 5))
    plt.plot(rsi_dates, rsi_vals, label="RSI Allocation", linewidth=2.0, alpha=0.85)
    plt.plot(bh_dates, bh_vals, label="Buy & Hold", linewidth=2.0, alpha=0.85, linestyle="--")
    plt.title("/".join(tickers) + " Equity Curve Comparison")
    plt.xlabel("Date")
    plt.ylabel("Equity")
    plt.legend()
    plt.tight_layout()
    plt.savefig("equity_curve_comparison.png")


if __name__ == "__main__":
    main(["MBT", "SOFR"])