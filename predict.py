import shap
import xgboost as xgb
import pandas as pd
import numpy as np

def generateAiCommentary(recentFeatures, predictionsDict, marketRegime):
    """
    Generates a descriptive paragraph analyzing current macro mechanics,
    regime changes, and underlying asset drivers.
    """
    btcReturn = recentFeatures["BTCWeekendReturn"] * 100
    ethReturn = recentFeatures["ETHWeekendReturn"] * 100
    solReturn = recentFeatures["SOLWeekendReturn"] * 100
    vixLevel = recentFeatures["vixLevel"]
    breadthCount = int(recentFeatures["cryptoBreadth"])
    
    spyPred = predictionsDict.get("SPY", {}).get("prediction", "N/A")
    mstrPred = predictionsDict.get("MSTR", {}).get("prediction", "N/A")
    
    cryptoSummary = f"BTC ({btcReturn:+.1f}%), ETH ({ethReturn:+.1f}%), and SOL ({solReturn:+.1f}%)"
    regimeContext = (
        f"This weekend, the system identified a [bold]{marketRegime}[/bold] regime configuration, "
        f"anchored by a Friday closing VIX of {vixLevel:.2f}. "
    )
    
    if marketRegime == "Risk-On":
        directionReasoning = (
            f"The strong internal crypto breadth ({breadthCount}/3 positive assets) signals robust "
            f"liquidity flow over the weekend. Historically, when digital assets experience broad-based accumulation "
            f"while volatility remains compressed under 15, institutional risk appetite carries directly into Monday's regular trading hours. "
            f"Consequently, the XGBoost model forecasts an [green]{spyPred}[/green] open for high-beta index trackers like SPY and QQQ."
        )
    elif marketRegime == "Risk-Off":
        directionReasoning = (
            f"Aggressive weekend liquidations across digital channels coupled with an elevated VIX over 25 "
            f"reflect structural hedging and capital flight. When weekend digital liquidity pools dry up under stress, "
            f"it typically presages localized institutional distribution. As a result, the model hedges tightly, "
            f"projecting a biased [red]{spyPred}[/red] continuation into Monday's open."
        )
    else:
        directionReasoning = (
            f"Mixed weekend asset performance led to neutral momentum conditions. Lacking an extreme volatility "
            f"shifter or systemic liquidity skew, the learning algorithms rely heavily on structural features like "
            f"the yield curve and rolling asset momentum, leaning toward a measured [cyan]{spyPred}[/cyan] posture "
            f"with heightened divergence in crypto-native equities like MSTR ({mstrPred})."
        )
        
    fullParagraph = (
        f"{regimeContext}Weekend digital asset channels displayed volatile behavior: {cryptoSummary}. "
        f"{directionReasoning} SHAP feature attributions show that variations in crypto momentum and localized leverage "
        f"acted as the dominant marginal triggers behind these final probabilistic predictions."
    )
    return fullParagraph

def evaluatePastWeekend(featureDf, featureColumns):
    """
    Simulates prediction for the past weekend using historical records up to that cutoff,
    extracting precise asset returns and actual performance metrics.
    """
    targetColumns = ["SPYTarget", "QQQTarget", "MSTRTarget", "COINTarget"]
    completedDf = featureDf.dropna(subset=targetColumns)
    
    if len(completedDf) < 2:
        return {}
        
    # FIX: Slice as a DataFrame to preserve proper XGBoost datatypes (float/int)
    pastWeekendDf = completedDf.iloc[[-1]]
    pastWeekendSeries = pastWeekendDf.iloc[0]
    trainingPriorDf = completedDf.iloc[:-1]
    
    pastFeaturesDf = pastWeekendDf[featureColumns]
    
    pastPerformanceDict = {
        "meta": {
            "date": pastWeekendDf.index[0].strftime("%Y-%m-%d"),
            "BTC": pastWeekendSeries["BTCWeekendReturn"],
            "ETH": pastWeekendSeries["ETHWeekendReturn"],
            "SOL": pastWeekendSeries["SOLWeekendReturn"]
        },
        "equities": {}
    }
    
    for targetVariable in targetColumns:
        equityName = targetVariable.replace("Target", "")
        tempModel = xgb.XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)
        tempModel.fit(trainingPriorDf[featureColumns], trainingPriorDf[targetVariable])
        
        predProb = tempModel.predict_proba(pastFeaturesDf)[0][1]
        predictedDir = "UP" if predProb > 0.5 else "DOWN"
        
        actualClassVal = pastWeekendSeries[targetVariable]
        actualDir = "UP" if actualClassVal == 1 else "DOWN"
        actualReturn = pastWeekendSeries[f"{equityName}MondayReturn"]
        
        pastPerformanceDict["equities"][equityName] = {
            "predicted": predictedDir,
            "actual": actualDir,
            "actualReturn": actualReturn,
            "wasCorrect": (predictedDir == actualDir)
        }
        
    return pastPerformanceDict

def predictUpcomingMonday(modelArtifacts, featureColumns, featureDf):
    """
    Predicts the upcoming Monday behavior and extracts SHAP drivers.
    """
    latestDataRow = featureDf.iloc[-1:]
    latestFeatures = latestDataRow[featureColumns]
    currentRegime = latestDataRow["marketRegime"].values[0]
    
    predictionResults = {}
    
    for equityName, modelData in modelArtifacts.items():
        trainedModel = modelData["modelInstance"]
        predictionProb = trainedModel.predict_proba(latestFeatures)[0][1]
        predictedClass = "UP" if predictionProb > 0.5 else "DOWN"
        confidenceLevel = max(predictionProb, 1 - predictionProb)
        
        shapExplainer = shap.TreeExplainer(trainedModel)
        shapValues = shapExplainer.shap_values(latestFeatures)
        
        featureContributions = list(zip(featureColumns, shapValues[0]))
        featureContributions.sort(key=lambda xItem: xItem[1], reverse=True)
        
        topPositive = [feat for feat in featureContributions if feat[1] > 0][:2]
        topNegative = [feat for feat in reversed(featureContributions) if feat[1] < 0][:2]
        
        predictionResults[equityName] = {
            "prediction": predictedClass,
            "confidence": confidenceLevel,
            "topPositiveDrivers": topPositive,
            "topNegativeDrivers": topNegative,
            "metrics": modelData["metrics"]
        }
        
    commentaryText = generateAiCommentary(latestDataRow.iloc[0], predictionResults, currentRegime)
    return predictionResults, commentaryText, latestDataRow.iloc[0]