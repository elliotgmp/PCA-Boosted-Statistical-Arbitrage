import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from typing import Tuple

def extract_pca_residuals(returns: pd.DataFrame, n_components: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
    '''
    Extrait les facteurs de marché via PCA et retourne les résidus idiosyncratiques.
    Attention: En production, utiliser une Rolling PCA pour éviter le look-ahead bias.
    '''
    pca = PCA(n_components=n_components)
    # Fit sur les rendements centrés
    returns_centered = returns - returns.mean()
    factors = pca.fit_transform(returns_centered)
    
    # Reconstruire les rendements systématiques
    systematic_returns = pd.DataFrame(
        pca.inverse_transform(factors) + returns.mean().values,
        index=returns.index,
        columns=returns.columns
    )
    
    # Calcul des résidus (idiosyncratiques)
    residuals = returns - systematic_returns
    return factors, residuals

def build_features(residuals: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    '''
    Génère des signaux techniques basés sur les résidus pour chaque action.
    Transforme les données en format "long" pour LightGBM.
    '''
    df_long = residuals.unstack().reset_index()
    df_long.columns = ['Ticker', 'Date', 'Residual']
    df_long = df_long.sort_values(['Ticker', 'Date'])
    
    # Features : Z-Score glissant, volatilité glissante
    df_long['Mean_20'] = df_long.groupby('Ticker')['Residual'].transform(lambda x: x.rolling(window).mean())
    df_long['Std_20'] = df_long.groupby('Ticker')['Residual'].transform(lambda x: x.rolling(window).std())
    df_long['Z_Score'] = (df_long['Residual'] - df_long['Mean_20']) / (df_long['Std_20'] + 1e-8)
    
    # Target : Résidu à T+1 (Mean Reversion)
    df_long['Target'] = df_long.groupby('Ticker')['Residual'].shift(-1)
    
    return df_long.dropna()
