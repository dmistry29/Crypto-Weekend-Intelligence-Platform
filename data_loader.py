import yfinance as yf
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

def fetchHistoricalData(tickerList, historyPeriod="3y"):
    """
    Downloads daily historical data for a given list of tickers.
    """
    dataDict = {}
    for tickerSymbol in tickerList:
        try:
            tickerObject = yf.Ticker(tickerSymbol)
            historyDf = tickerObject.history(period=historyPeriod)
            historyDf.index = historyDf.index.tz_localize(None)
            dataDict[tickerSymbol] = historyDf
        except Exception as fetchError:
            logging.error(f"Failed to fetch data for {tickerSymbol}: {fetchError}")
    return dataDict

def prepareCombinedDataset():
    """
    Main orchestration function to fetch all required project data.
    """
    cryptoTickers = ["BTC-USD", "ETH-USD", "SOL-USD"]
    marketTickers = ["SPY", "QQQ", "MSTR", "COIN", "^VIX", "^TNX", "^IRX"]
    
    allTickers = cryptoTickers + marketTickers
    historicalData = fetchHistoricalData(allTickers)
    
    return historicalData