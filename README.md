# Crypto Weekend Market Intelligence

## Project Motivation
Cryptocurrency markets trade 24/7, while traditional equity markets close over the weekend. This project aims to determine if weekend cryptocurrency price action, breadth, and volatility provide statistically significant predictive signals for Monday equity market behavior—specifically for major indices (SPY, QQQ) and crypto-correlated equities (MSTR, COIN).

Designed as an end-to-end local machine learning pipeline, this project emphasizes clean architecture, quantitative rigor, and interpretability over visual bloat.

## Methodology
1. **Data Acquisition**: Automatically pulls 3 years of daily historical data using `yfinance` for Cryptos (BTC, ETH, SOL), Equities (SPY, QQQ, MSTR, COIN), and Context Variables (^VIX, ^TNX, ^IRX).
2. **Feature Engineering**: Isolates the "Friday Close to Sunday Close" window. Calculates weekend returns, market breadth, yield curve differentials, and volatility.
3. **Market Regime Detection**: Classifies weeks as `Risk-On`, `Neutral`, or `Risk-Off` based on VIX thresholds and weekend crypto momentum.
4. **Model Training**: Utilizes `XGBoost` classifiers wrapped in Time Series Cross-Validation to prevent data leakage.
5. **Explainability**: Applies `SHAP` (SHapley Additive exPlanations) to interpret model decisions and identify primary feature drivers for individual predictions.

## Installation & How to Run
This project runs entirely locally and requires no cloud infrastructure or databases.

1. Clone the repository.
2. Install the requirements:
   ```bash
   pip install -r requirements.txt
3. Run the project
   ```bash
   python main.py
