from ibapi.client import *
from ibapi.wrapper import *

import datetime
import time
import threading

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

'''mycontract = Contract()
mycontract.symbol = "PLTR"
mycontract.secType = "STK"
mycontract.exchange = "SMART"
mycontract.currency = "USD"'''

'''mycontract = Contract()
mycontract.symbol = "ES"
mycontract.secType = "FUT"
mycontract.exchange = "CME"
mycontract.currency = "USD"
mycontract.lastTradeDateOrContractMonth = "202512"'''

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