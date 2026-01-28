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

    def headTimestamp(self, reqId, headTimestamp):
        print(headTimestamp)
        print(datetime.datetime.fromtimestamp(int(headTimestamp)))
        self.cancelHeadTimeStamp(reqId)

    def contractDetails(self, reqId: int, contractDetails: ContractDetails):
        print(contractDetails.contract)

        # market order
        '''myorder = Order()
        myorder.orderId = reqId
        myorder.action = "BUY"
        myorder.orderType = "MKT"
        myorder.totalQuantity = 10'''

        # limit order
        myorder = Order()
        myorder.orderId = reqId
        myorder.action = "BUY"
        myorder.tif = "GTC"
        myorder.orderType = "LMT"
        myorder.lmtPrice = 144.80
        myorder.totalQuantity = 10
        
        self.placeOrder(reqId, contractDetails.contract, myorder)
        #self.disconnect()

app = TestApp()
app.connect("127.0.0.1", port, 0)
threading.Thread(target=app.run).start()
time.sleep(1)

