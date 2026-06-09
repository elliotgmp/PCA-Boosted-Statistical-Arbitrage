import logging
from data_loader import fetch_data, get_returns
from features import extract_pca_residuals, build_features
from model import train_lightgbm
from backtest import run_backtest

# Tickers pour le test (un petit échantillon du S&P500 pour la rapidité)
TICKERS = ['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'TSLA', 'JPM', 'V', 'JNJ', 'WMT', 
           'PG', 'MA', 'HD', 'CVX', 'LLY', 'BAC', 'PFE', 'KO', 'PEP', 'COST']

def main():
    print("1. Téléchargement des données...")
    prices = fetch_data(TICKERS, '2015-01-01', '2023-01-01')
    returns = get_returns(prices)
    
    print("2. Extraction des résidus PCA...")
    _, residuals = extract_pca_residuals(returns, n_components=3)
    
    print("3. Ingénierie des features...")
    features_df = build_features(residuals)
    
    print("4. Entraînement LightGBM...")
    # On garde les 2 dernières années pour le test
    train_split_date = '2021-01-01'
    model, test_predictions = train_lightgbm(features_df, train_split_date)
    
    print("5. Exécution du Backtest...")
    run_backtest(test_predictions, transaction_cost=0.0005)

if __name__ == "__main__":
    main()
