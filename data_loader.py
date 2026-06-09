import yfinance as yf
import pandas as pd
from typing import List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def fetch_data(tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    '''
    Télécharge et nettoie les prix de clôture ajustés pour un univers d'actions.
    '''
    logger.info(f"Téléchargement des données pour {len(tickers)} tickers de {start_date} à {end_date}.")
    df = yf.download(tickers, start=start_date, end=end_date)['Adj Close']
    
    # Nettoyage : suppression des colonnes avec plus de 10% de valeurs manquantes
    threshold = int(len(df) * 0.9)
    df = df.dropna(axis=1, thresh=threshold)
    
    # Forward fill puis backward fill pour les NAs restants
    df = df.ffill().bfill()
    
    logger.info(f"Données nettoyées. Shape final : {df.shape}")
    return df

def get_returns(prices: pd.DataFrame) -> pd.DataFrame:
    '''Calcule les rendements logarithmiques quotidiens.'''
    import numpy as np
    return np.log(prices / prices.shift(1)).dropna()
