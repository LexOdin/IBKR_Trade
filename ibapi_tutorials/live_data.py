from ibapi.client import *
from ibapi.wrapper import *

import time
import threading
from ibapi.ticktype import TickTypeEnum

class TestApp(EClient, EWrapper):
    def __init__(self):
        EClient.__init__(self, self)
        self.orderID = None
        self._next_id_event = threading.Event()

    def nextValidId(self, orderID):
        self.orderID = orderID
        self._next_id_event.set()

    def nextId(self):
        if self.orderID is None:
            raise RuntimeError("orderID not initialized; wait for nextValidId")
        self.orderID += 1
        return self.orderID

    def currentTime(self, time):
        print(time)

    # Keep in sync with current ibapi error callback signature.
    def error(self, reqId, errorTime, errorCode, errorMsg, advancedOrderRejectJson=""):
        print(f"Error. reqId={reqId} time={errorTime} code={errorCode} msg={errorMsg}")
        if advancedOrderRejectJson:
            print(f"AdvancedOrderRejectJson={advancedOrderRejectJson}")

    def contractDetails(self, reqId, contractDetails, args=None):
        attrs = vars(contractDetails)
        if(args == None):
            print("\n".join(f"{name}: {value}" for name,value in attrs.items() if len(str(value)) > 0))
            #print(contractDetails.contract)
        else:
            print("\n".join(f"{name}: {value}" for name,value in attrs.items() if len(str(value)) > 0 and str(name) in args))

    def contractDetailsEnd(self, reqId):
        print("End of Contract Details")
        self.disconnect()

    def tickPrice(self, reqId, ticktype, price, attribute):
        print(f"reqId: {reqId}\nticktype: {TickTypeEnum.toStr(ticktype)}\nprice: {price}\nattribute: {attribute}")

    def tickSize(self, reqId, ticktype, size):
        print(f"reqId: {reqId}\nticktype: {TickTypeEnum.toStr(ticktype)}\nsize: {size}")

app = TestApp()

# TWS Live 7496
# TWS Paper 7497
# IBG Live 4001
# IBG Paper 4002

app.connect("127.0.0.1", 7497, 0)
threading.Thread(target=app.run).start()

time.sleep(1)

'''for i in range(0, 5):
    print(app.nextId())
    app.reqCurrentTime()'''

# STK STOCK
# OPT OPTION
# FUT FUTURE
# IND INDEX
# FOP FUTURES OPTION
# CASH FOREX PAIR
# BAG COMBO
# WAR WARRANT
# BOND
# CMDTY COMMODITY
# NEWS
# FUND MUTUAL FUND

mycontract = Contract()
# Stock
'''mycontract.symbol = "AAPL"
mycontract.secType = "STK"
mycontract.currency = "USD"
mycontract.exchange = "SMART"
mycontract.primaryExchange = "NASDAQ"'''

# Future
mycontract.symbol = "JPY"
mycontract.secType = "FUT"
mycontract.currency = "USD"
# no smart routing for futures
mycontract.exchange = "CME" 
# March 2026 contract month (H = March)
#mycontract.lastTradeDateOrContractMonth = "202603"
## Alternative: use the local symbol instead of expiry
mycontract.localSymbol = "6JJ6"

# Option
'''mycontract.symbol = "SPX"
mycontract.secType = "OPT"
mycontract.currency = "USD"
mycontract.exchange = "SMART" 
mycontract.lastTradeDateOrContractMonth = "20260130"
mycontract.right = "C"
mycontract.tradingClass = "SPXW"
mycontract.strike = 5900'''

#app.reqContractDetails(app.nextId(), mycontract)

# live 1, frozen 2, delayed 3, delayed frozen 4
app.reqMarketDataType(3)
app.reqMktData(app.nextId(), mycontract, "232", False, False, [])