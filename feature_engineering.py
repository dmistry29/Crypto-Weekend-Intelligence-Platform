import pandas as pd
import numpy as np

def determineMarketRegime(vixLevel, btcMomentum):
    """
    Simple regime classifier based on volatility and crypto momentum.
    """
    if vixLevel > 25 and btcMomentum < 0:
        return "Risk-Off"
    elif vixLevel < 15 and btcMomentum > 0:
        return "Risk-On"
    else:
        return "Neutral"

def buildFeatureSet(dataDict):
    """
    Engineers weekend features and aligns them with Monday target variables.
    Saves raw percentage returns alongside binary classification targets.
    """
    tradingFridays = dataDict["SPY"].resample("W-FRI").last().index
    featureRecords = []

    for fridayDate in tradingFridays:
        sundayDate = fridayDate + pd.Timedelta(days=2)
        mondayDate = fridayDate + pd.Timedelta(days=3)
        
        featureRow = {"fridayDate": fridayDate}
        isValidWeek = True
        
        # 1. Crypto Weekend Features (Friday Close to Sunday Close)
        positiveCryptoCount = 0
        cryptoReturns = []
        
        for cryptoTicker in ["BTC-USD", "ETH-USD", "SOL-USD"]:
            cryptoDf = dataDict[cryptoTicker]
            try:
                fridayClose = cryptoDf.loc[:fridayDate].iloc[-1]["Close"]
                sundayClose = cryptoDf.loc[:sundayDate].iloc[-1]["Close"]
                weekendReturn = (sundayClose - fridayClose) / fridayClose
                
                featureRow[f"{cryptoTicker[:3]}WeekendReturn"] = weekendReturn
                cryptoReturns.append(weekendReturn)
                
                if weekendReturn > 0:
                    positiveCryptoCount += 1
            except IndexError:
                isValidWeek = False
                break
                
        if not isValidWeek:
            continue
            
        featureRow["cryptoBreadth"] = positiveCryptoCount
        featureRow["avgCryptoReturn"] = np.mean(cryptoReturns)
        
        # 2. Context Indicators (Using Friday data)
        try:
            featureRow["vixLevel"] = dataDict["^VIX"].loc[:fridayDate].iloc[-1]["Close"]
            featureRow["tnxYield"] = dataDict["^TNX"].loc[:fridayDate].iloc[-1]["Close"]
            featureRow["irxYield"] = dataDict["^IRX"].loc[:fridayDate].iloc[-1]["Close"]
            featureRow["yieldCurve"] = featureRow["tnxYield"] - featureRow["irxYield"]
        except IndexError:
            continue
            
        # Regime Detection
        btcMomentum = featureRow.get("BTCWeekendReturn", 0)
        featureRow["marketRegime"] = determineMarketRegime(featureRow["vixLevel"], btcMomentum)
        
        # 3. Target Variables & Continuous Monday Returns
        for equityTicker in ["SPY", "QQQ", "MSTR", "COIN"]:
            equityDf = dataDict[equityTicker]
            try:
                fridayEquityClose = equityDf.loc[:fridayDate].iloc[-1]["Close"]
                mondayData = equityDf.loc[fridayDate + pd.Timedelta(days=1):mondayDate]
                if len(mondayData) > 0:
                    mondayEquityClose = mondayData.iloc[0]["Close"]
                    mondayPctReturn = (mondayEquityClose - fridayEquityClose) / fridayEquityClose
                    
                    featureRow[f"{equityTicker}MondayReturn"] = mondayPctReturn
                    featureRow[f"{equityTicker}Target"] = int(mondayPctReturn > 0)
                else:
                    featureRow[f"{equityTicker}MondayReturn"] = np.nan
                    featureRow[f"{equityTicker}Target"] = np.nan
            except IndexError:
                featureRow[f"{equityTicker}MondayReturn"] = np.nan
                featureRow[f"{equityTicker}Target"] = np.nan
                
        featureRecords.append(featureRow)

    featureDf = pd.DataFrame(featureRecords).set_index("fridayDate")
    return featureDf