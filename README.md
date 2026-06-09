# PCA-Boosted Statistical Arbitrage

This project implements a cross-sectional statistical arbitrage (StatArb) strategy on a universe of US equities. 

The approach relies on return decomposition via Principal Component Analysis (PCA) to isolate systematic risk, followed by modeling the idiosyncratic residuals using gradient boosted decision trees (LightGBM) to capture mean-reversion effects.

## Methodology

1. **Factor Extraction (PCA):** Decomposition of daily returns to extract principal components representing latent market risk factors.
2. **Residual Calculation:** Regression of each stock's returns against the extracted factors to isolate the idiosyncratic component.
3. **Feature Engineering:** Creation of local quantitative signals (rolling Z-score, volatility, momentum) based on the historical residuals.
4. **Modeling (LightGBM):** Training a robust non-linear model to predict the residual return at T+1. Data is strictly split chronologically to prevent any look-ahead bias.
5. **Vectorized Backtest:** Simulation of a daily Market-Neutral (Long/Short) portfolio, adjusted for transaction costs based on portfolio turnover.

## Project Structure

- `data_loader.py`: Data acquisition and cleaning pipeline via `yfinance` (handling NaNs and forward-filling).
- `features.py`: PCA extraction logic and computation of technical signals on the residuals.
- `model.py`: Temporal train/test splitting, hyperparameter configuration, and LightGBM model training.
- `backtest.py`: Vectorized backtesting engine, transaction cost implementation, and performance evaluation (Sharpe Ratio, Max Drawdown).
- `main.py`: Orchestration script executing the end-to-end pipeline.
- `requirements.txt`: Environment dependencies.

## Usage

Clone the repository and install the required dependencies:

```bash
pip install -r requirements.txt
python main.py
