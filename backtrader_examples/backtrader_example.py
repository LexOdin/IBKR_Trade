"""Very short Backtrader example: buy 1 share on first bar, sell on last."""

import backtrader as bt
from ibapi.client import *
from ibapi.wrapper import *

import datetime
import time
import threading

# region Backtrader API
class BuySellOnce(bt.Strategy):
    def __init__(self):
        self._ordered = False

    def next(self):
        if not self._ordered:
            self.buy(size=1)
            self._ordered = True

    def stop(self):
        if self.position.size > 0:
            self.close()


def main():
    cerebro = bt.Cerebro()
    cerebro.addstrategy(BuySellOnce)

    # CSV must have: Date,Open,High,Low,Close,Volume
    data = bt.feeds.GenericCSVData(
        dataname="sample.csv",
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

    cerebro.broker.setcash(10000.0)
    cerebro.run()
    print(f"Final equity: {cerebro.broker.getvalue():.2f}")
# endregion

# region IB API
port = 7497

class TestApp(EClient, EWrapper):
    def __init__(self):
        EClient.__init__(self, self)
    
    def nextValidId(self, orderId: OrderId):
        self.orderId = orderId

    def nextId(self):
        self.orderId += 1
        return self.orderId

    def error(self, reqId, errorTime, errorCode, errorMsg, advancedOrderRejectJson=""):
        print(f"Error. reqId={reqId} time={errorTime} code={errorCode} msg={errorMsg}")
        if advancedOrderRejectJson:
            print(f"AdvancedOrderRejectJson={advancedOrderRejectJson}")

    def historicalData(self, reqId, bar):
        print(f"{reqId}\n{(bar.open + bar.close)/2}\n")

    def historicalDataEnd(self, reqId, start, end):
        print(f"Historical Data ended for {reqId}. Started at {start}, ending at {end}")
        self.cancelHistoricalData(reqId)

app = TestApp()
app.connect("127.0.0.1", port, 0)
threading.Thread(target=app.run).start()
time.sleep(1)

mycontract = Contract()
mycontract.symbol = "PLTR"
mycontract.secType = "STK"
mycontract.exchange = "SMART"
mycontract.currency = "USD"

# 1 is UTC(str, more manual), 2 is epoch(int, for automated) for last integer
app.reqHeadTimeStamp(app.nextId(), mycontract, "TRADES", 1, 2)

app.reqHistoricalData(
    app.nextId(), 
    mycontract, 
    "20240523 15:00:00 US/Eastern", 
    "5 D", 
    "8 hours", 
    "TRADES", 
    0, 
    2, 
    False,
    []
)

# endregion

'''if __name__ == "__main__":
    main()
'''