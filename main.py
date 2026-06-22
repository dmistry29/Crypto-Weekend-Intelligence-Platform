from data_loader import prepareCombinedDataset
from feature_engineering import buildFeatureSet
from train_model import trainModels
from predict import predictUpcomingMonday, evaluatePastWeekend
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

def displayTerminalReport(predictionsDict, aiCommentary, latestFeatures, pastPerformance):
    consoleOut = Console()
    
    consoleOut.print("\n")
    consoleOut.print(Panel("[bold gold1]Crypto Weekend Market Intelligence Platform[/bold gold1]", expand=False, border_style="gold1"))
    consoleOut.print("\n")
    
    # 1. Past Weekend Deep-Dive Verification
    if pastPerformance:
        pastMeta = pastPerformance["meta"]
        pastCryptoTable = Table(title=f"Past Weekend Crypto Activity (Week of {pastMeta['date']})", show_header=True, header_style="bold magenta")
        pastCryptoTable.add_column("Asset", justify="center")
        pastCryptoTable.add_column("Weekend Performance", justify="right")
        
        for assetTicker in ["BTC", "ETH", "SOL"]:
            retVal = pastMeta[assetTicker] * 100
            colorStr = "green" if retVal > 0 else "red"
            pastCryptoTable.add_row(assetTicker, f"[{colorStr}]{retVal:+.2f}%[/{colorStr}]")
            
        pastEquityTable = Table(title="Past Monday Model Forecast vs Actual Market Realization", show_header=True, header_style="bold hot_pink")
        pastEquityTable.add_column("Equity", justify="left")
        pastEquityTable.add_column("Model Prediction", justify="center")
        pastEquityTable.add_column("Actual Monday Open", justify="center")
        pastEquityTable.add_column("Actual Return %", justify="right")
        pastEquityTable.add_column("Status", justify="right")
        
        for equityKey, perfMetrics in pastPerformance["equities"].items():
            predString = perfMetrics["predicted"]
            actString = perfMetrics["actual"]
            pctMove = perfMetrics["actualReturn"] * 100
            isCorrect = perfMetrics["wasCorrect"]
            
            predColor = "green" if predString == "UP" else "red"
            actColor = "green" if actString == "UP" else "red"
            moveColor = "green" if pctMove > 0 else "red"
            statusString = "[bold green]CORRECT[/bold green]" if isCorrect else "[bold red]WRONG[/bold red]"
            
            pastEquityTable.add_row(
                equityKey, 
                f"[{predColor}]{predString}[/{predColor}]", 
                f"[{actColor}]{actString}[/{actColor}]", 
                f"[{moveColor}]{pctMove:+.2f}%[/{moveColor}]",
                statusString
            )
            
        consoleOut.print(pastCryptoTable)
        consoleOut.print(pastEquityTable)
        consoleOut.print("\n" + "─" * 80 + "\n")

    # 2. Current Weekend Snapshot Table
    snapshotTable = Table(title="Current Weekend Live Crypto Activity", show_header=True, header_style="bold purple")
    snapshotTable.add_column("Asset", justify="center")
    snapshotTable.add_column("Weekend Return", justify="right")
    
    for assetTicker in ["BTC", "ETH", "SOL"]:
        retVal = latestFeatures[f"{assetTicker}WeekendReturn"] * 100
        colorStr = "green" if retVal > 0 else "red"
        snapshotTable.add_row(assetTicker, f"[{colorStr}]{retVal:+.2f}%[/{colorStr}]")
    consoleOut.print(snapshotTable)
    consoleOut.print("\n")
        
    # 3. Upcoming Monday Predictions Table
    predTable = Table(title="Upcoming Monday Forward-Looking Targets", show_header=True, header_style="bold cyan")
    predTable.add_column("Equity", justify="left")
    predTable.add_column("Prediction", justify="center")
    predTable.add_column("Confidence", justify="right")
    predTable.add_column("Historical CV Accuracy", justify="right")
    predTable.add_column("Key SHAP Structural Driver", justify="left")
    
    for equityKey, predData in predictionsDict.items():
        predDir = predData["prediction"]
        confLvl = predData["confidence"] * 100
        accScore = predData["metrics"]["Accuracy"] * 100
        dirColor = "green" if predDir == "UP" else "red"
        
        topDriverName = "N/A"
        if predData["topPositiveDrivers"]:
            topDriverName = predData["topPositiveDrivers"][0][0]
        elif predData["topNegativeDrivers"]:
            topDriverName = predData["topNegativeDrivers"][0][0]
            
        predTable.add_row(
            equityKey, 
            f"[{dirColor}][bold]{predDir}[/bold][/{dirColor}]", 
            f"{confLvl:.1f}%", 
            f"{accScore:.1f}%",
            topDriverName
        )
    consoleOut.print(predTable)
    consoleOut.print("\n")
    
    # 4. Expanded Structural Narrative
    consoleOut.print(Panel(aiCommentary, title="Advanced ML Commentary Engine", border_style="blue", padding=(1, 2)))
    consoleOut.print("\n")

def runPipeline():
    print("Fetching global market matrices via yfinance...")
    rawDataDict = prepareCombinedDataset()
    
    print("Structuring tracking windows and isolating features...")
    engineeredFeatures = buildFeatureSet(rawDataDict)
    
    print("Calculating out-of-sample performance matrices for prior weekend...")
    pastPerformance = evaluatePastWeekend(engineeredFeatures, [col for col in engineeredFeatures.columns if "Target" not in col and "MondayReturn" not in col and col != "marketRegime"])
    
    print("Training predictive models with walk-forward validation panels...")
    trainedModels, featureCols = trainModels(engineeredFeatures)
    
    print("Extracting asset-level localized SHAP importance mappings...")
    predictionsData, commentaryStr, recentFeat = predictUpcomingMonday(trainedModels, featureCols, engineeredFeatures)
    
    displayTerminalReport(predictionsData, commentaryStr, recentFeat, pastPerformance)

if __name__ == "__main__":
    runPipeline()