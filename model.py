import lightgbm as lgb
import pandas as pd
from typing import Tuple

def train_lightgbm(df: pd.DataFrame, train_split_date: str) -> Tuple[lgb.Booster, pd.DataFrame]:
    '''
    Sépare les données chronologiquement et entraîne un modèle LightGBM.
    '''
    train_data = df[df['Date'] < train_split_date]
    test_data = df[df['Date'] >= train_split_date]
    
    features = ['Residual', 'Mean_20', 'Std_20', 'Z_Score']
    
    X_train = train_data[features]
    y_train = train_data['Target']
    X_test = test_data[features]
    y_test = test_data['Target']
    
    train_set = lgb.Dataset(X_train, label=y_train)
    test_set = lgb.Dataset(X_test, label=y_test, reference=train_set)
    
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'feature_fraction': 0.8,
        'verbose': -1
    }
    
    model = lgb.train(
        params,
        train_set,
        num_boost_round=200,
        valid_sets=[train_set, test_set]
    )
    
    # Prédictions sur le test set
    test_data = test_data.copy()
    test_data['Prediction'] = model.predict(X_test)
    
    return model, test_data
