import os
import sys
import json
import argparse
import optuna
import numpy as np
import pandas as pd
import lightgbm as lgb

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import calculate_group_metric, decide_lam

CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

# 튜닝 시에는 빠른 탐색을 위해 9개 분위수 사용
QUANTILES_TUNE = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

def objective(trial, X_train, y_train, X_val, y_val, capacity):
    # Search Space
    num_leaves = trial.suggest_int('num_leaves', 15, 127)
    min_data_in_leaf = trial.suggest_int('min_data_in_leaf', 20, 500)
    feature_fraction = trial.suggest_float('feature_fraction', 0.4, 1.0)
    bagging_fraction = trial.suggest_float('bagging_fraction', 0.4, 1.0)
    lam = trial.suggest_float('lam', 0.5, 2.5)
    
    lgb_base_params = {
        'objective': 'quantile',
        'metric': 'quantile',
        'learning_rate': 0.05,
        'num_leaves': num_leaves,
        'min_data_in_leaf': min_data_in_leaf,
        'feature_fraction': feature_fraction,
        'bagging_fraction': bagging_fraction,
        'bagging_freq': 1,
        'random_state': 42,
        'num_threads': 12,
        'verbosity': -1
    }
    
    pred_lgb = np.zeros((len(X_val), len(QUANTILES_TUNE)))
    
    lgb_train_data = lgb.Dataset(X_train, y_train)
    lgb_val_data = lgb.Dataset(X_val, y_val, reference=lgb_train_data)
    
    for q_idx, q in enumerate(QUANTILES_TUNE):
        lgb_params = lgb_base_params.copy()
        lgb_params['alpha'] = q
        
        lgb_model = lgb.train(
            lgb_params,
            lgb_train_data,
            num_boost_round=1000,
            valid_sets=[lgb_val_data],
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )
        pred_lgb[:, q_idx] = lgb_model.predict(X_val, num_iteration=lgb_model.best_iteration)
        
    pred_lgb = np.sort(pred_lgb, axis=1)
    
    # decide_lam으로 예측값 도출 및 스코어 계산
    final_preds = np.clip(decide_lam(pred_lgb, capacity, lam), 0, capacity)
    score, _, _ = calculate_group_metric(y_val.values, final_preds, capacity)
    
    return score

def tune_group(group_num, n_trials=30):
    print(f"\n============================================================")
    print(f"  Optuna TPE Tuning - Group {group_num} ({n_trials} trials)")
    print(f"============================================================")
    
    train_path = f"data/cleansed_group{group_num}_train.csv"
    if not os.path.exists(train_path):
        print(f"Error: {train_path} does not exist. Run preprocess.py first.")
        return None
        
    df = pd.read_csv(train_path)
    target_col = f"kpx_group_{group_num}"
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    df['forecast_kst_dtm'] = pd.to_datetime(df['forecast_kst_dtm'])
    
    exclude_cols = ['forecast_kst_dtm', target_col]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    
    # Holdout Split (2022-2023 Train, 2024 Val)
    train_mask = df['forecast_kst_dtm'] < '2024-01-01 00:00:00'
    val_mask = df['forecast_kst_dtm'] >= '2024-01-01 00:00:00'
    
    X_train = df[train_mask][feature_cols].reset_index(drop=True)
    y_train = df[train_mask][target_col].reset_index(drop=True)
    X_val = df[val_mask][feature_cols].reset_index(drop=True)
    y_val = df[val_mask][target_col].reset_index(drop=True)
    
    capacity = CAPACITY_KWH[group_num]
    
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize')
    
    # 튜닝 진행 상황 콜백 함수
    def callback(study, trial):
        print(f"    Trial {trial.number:2d}/{n_trials} | Current Score: {trial.value:.5f} (Best: {study.best_value:.5f})", flush=True)
        
    study.optimize(lambda t: objective(t, X_train, y_train, X_val, y_val, capacity), n_trials=n_trials, callbacks=[callback])
    
    print(f"  * Group {group_num} Best Score: {study.best_value:.5f}")
    print(f"  * Best Params: {study.best_params}")
    
    return study.best_params, study.best_value

def main():
    parser = argparse.ArgumentParser(description="TPE Hyperparameter Tuning for Quantile Model")
    parser.add_argument('--trials', type=int, default=30)
    args = parser.parse_args()
    
    best_params_all = {}
    
    for g in [1, 2, 3]:
        best_params, best_score = tune_group(g, n_trials=args.trials)
        if best_params:
            best_params_all[g] = {
                'params': best_params,
                'score': best_score
            }
            
    # Save parameters to json
    output_path = 'data/optuna_best_quantile_params.json'
    with open(output_path, 'w') as f:
        json.dump(best_params_all, f, indent=4)
        
    print(f"\nOptuna TPE Tuning completed! Parameters saved to {output_path}")

if __name__ == '__main__':
    main()
