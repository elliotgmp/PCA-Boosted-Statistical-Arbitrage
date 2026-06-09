import pandas as pd
import numpy as np

def run_backtest(test_predictions: pd.DataFrame, transaction_cost: float = 0.0005) -> pd.DataFrame:
    '''
    Simule une stratégie Market-Neutral basée sur les prédictions.
    Cost = 5 basis points par défaut.
    '''
    # Pivot pour revenir en format (Dates x Tickers)
    preds_wide = test_predictions.pivot(index='Date', columns='Ticker', values='Prediction')
    actuals_wide = test_predictions.pivot(index='Date', columns='Ticker', values='Target')
    
    # Allocation Long/Short Market Neutral simple
    # On normalise les prédictions en cross-section chaque jour (Z-score des prédictions)
    daily_mean = preds_wide.mean(axis=1)
    daily_std = preds_wide.std(axis=1)
    weights = preds_wide.sub(daily_mean, axis=0).div(daily_std, axis=0)
    
    # Normalisation pour que la somme des valeurs absolues des poids soit 1 (levier de 1)
    weights = weights.div(weights.abs().sum(axis=1), axis=0)
    
    # Calcul des rendements bruts du portefeuille
    portfolio_returns = (weights * actuals_wide).sum(axis=1)
    
    # Estimation des coûts de transaction (rotation du portefeuille)
    turnover = weights.diff().abs().sum(axis=1)
    turnover.iloc[0] = weights.iloc[0].abs().sum() # Achat initial
    costs = turnover * transaction_cost
    
    # Rendement net
    net_returns = portfolio_returns - costs
    
    # Métriques
    sharpe = np.sqrt(252) * net_returns.mean() / net_returns.std()
    cumulative_return = (1 + net_returns).cumprod()
    max_drawdown = (cumulative_return.cummax() - cumulative_return).max()
    
    print(f"--- Backtest Results ---")
    print(f"Annualized Sharpe Ratio : {sharpe:.2f}")
    print(f"Max Drawdown            : {max_drawdown:.2%}")
    print(f"Total Net Return        : {cumulative_return.iloc[-1] - 1:.2%}")
    
    return pd.DataFrame({'Net_Return': net_returns, 'Cumulative': cumulative_return})
