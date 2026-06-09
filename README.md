# PCA-Boosted Statistical Arbitrage

Ce projet implémente une stratégie d'arbitrage statistique (StatArb) *cross-sectional* sur un univers d'actions américaines. 

L'approche repose sur la décomposition des rendements via l'Analyse en Composantes Principales (PCA) pour isoler le risque systématique, suivie d'une modélisation des résidus idiosyncratiques à l'aide d'arbres de décision boostés (LightGBM) pour capter les effets de retour à la moyenne (*mean-reversion*).

## Méthodologie

1. **Extraction de Facteurs (PCA) :** Décomposition des rendements quotidiens pour extraire les composants principaux représentant les facteurs de risque latents du marché.
2. **Calcul des Résidus :** Régression des rendements de chaque action sur les facteurs extraits pour obtenir la part idiosyncratique.
3. **Feature Engineering :** Création de signaux quantitatifs locaux (Z-score glissant, volatilité, momentum) basés sur l'historique des résidus.
4. **Modélisation (LightGBM) :** Entraînement d'un modèle non-linéaire robuste pour prédire le rendement résiduel à $T+1$. Les données sont strictement séparées chronologiquement pour éviter tout *look-ahead bias*.
5. **Backtest Vectorisé :** Simulation d'un portefeuille *Market-Neutral* (Long/Short) quotidien, ajusté des coûts de transaction (rotation du portefeuille).

## Structure du Projet

- `data_loader.py` : Pipeline d'acquisition et de nettoyage des données via `yfinance` (gestion des NaNs).
- `features.py` : Logique d'extraction de la PCA et calcul des signaux techniques sur les résidus.
- `model.py` : Séparation des sets (train/test) temporelle, paramétrage et entraînement du LightGBM.
- `backtest.py` : Moteur de backtest vectorisé, implémentation des coûts de transaction, calcul de performance (Sharpe, Drawdown).
- `main.py` : Script d'orchestration exécutant le pipeline end-to-end.
- `requirements.txt` : Dépendances environnementales.

## Utilisation

Clonez le repository et installez les dépendances :

```bash
pip install -r requirements.txt
python main.py
