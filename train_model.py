import xgboost as xgb
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def trainModels(featureDf):
    """
    Trains XGBoost models using Time Series Cross Validation on completed historical weeks.
    """
    targetColumns = ["SPYTarget", "QQQTarget", "MSTRTarget", "COINTarget"]
    returnColumns = ["SPYMondayReturn", "QQQMondayReturn", "MSTRMondayReturn", "COINMondayReturn"]
    
    featureColumns = [
        colName for colName in featureDf.columns 
        if colName not in targetColumns and colName not in returnColumns and colName != "marketRegime"
    ]
    
    cleanTrainingDf = featureDf.dropna(subset=targetColumns)
    timeSplitter = TimeSeriesSplit(n_splits=5)
    modelArtifacts = {}
    
    for targetVariable in targetColumns:
        equityName = targetVariable.replace("Target", "")
        baseModel = xgb.XGBClassifier(
            n_estimators=100, 
            learning_rate=0.05, 
            max_depth=3,
            objective="binary:logistic",
            random_state=42
        )
        
        featureMatrix = cleanTrainingDf[featureColumns]
        targetVector = cleanTrainingDf[targetVariable]
        
        accScores, precScores, recScores, f1Scores = [], [], [], []
        
        for trainIndex, testIndex in timeSplitter.split(featureMatrix):
            trainX, testX = featureMatrix.iloc[trainIndex], featureMatrix.iloc[testIndex]
            trainY, testY = targetVector.iloc[trainIndex], targetVector.iloc[testIndex]
            
            baseModel.fit(trainX, trainY)
            predictionY = baseModel.predict(testX)
            
            accScores.append(accuracy_score(testY, predictionY))
            precScores.append(precision_score(testY, predictionY, zero_division=0))
            recScores.append(recall_score(testY, predictionY, zero_division=0))
            f1Scores.append(f1_score(testY, predictionY, zero_division=0))
            
        finalModel = xgb.XGBClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)
        finalModel.fit(featureMatrix, targetVector)
        
        modelArtifacts[equityName] = {
            "modelInstance": finalModel,
            "metrics": {
                "Accuracy": sum(accScores) / len(accScores) if accScores else 0.0,
                "Precision": sum(precScores) / len(precScores) if precScores else 0.0,
                "Recall": sum(recScores) / len(recScores) if recScores else 0.0,
                "F1_Score": sum(f1Scores) / len(f1Scores) if f1Scores else 0.0
            }
        }
        
    return modelArtifacts, featureColumns