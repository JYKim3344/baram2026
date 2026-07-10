import os
import sys
import json
import argparse
import pickle
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostRegressor, Pool

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import calculate_group_metric, decide_lam

CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

QUANTILES = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
ALPHA_STR = ",".join(str(round(q, 2)) for q in QUANTILES)

def train_and_evaluate_group(group_num, use_cleansed=True, use_gpu=False, retrain=False, lam=1.5):
    mode_str = "RETRAIN (Full Data)" if retrain else "HOLDOUT VALIDATION (2024)"
    print(f"\n============================================================")
    print(f"  Quantile Pipeline - Training Group {group_num} [{mode_str}]")
    print(f"  Lambda (λ): {lam}")
    print(f"============================================================")
    
    prefix = "cleansed_" if use_cleansed else ""
    train_path = f"data/{prefix}group{group_num}_train.csv"
    if not os.path.exists(train_path):
        print(f"Error: {train_path} does not exist. Run preprocess.py first.")
        return None
        
    df = pd.read_csv(train_path)
    target_col = f"kpx_group_{group_num}"
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    df['forecast_kst_dtm'] = pd.to_datetime(df['forecast_kst_dtm'])
    
    exclude_cols = ['forecast_kst_dtm', target_col]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    
    # Chronological split
    train_mask = df['forecast_kst_dtm'] < '2024-01-01 00:00:00'
    val_mask = df['forecast_kst_dtm'] >= '2024-01-01 00:00:00'
    
    if retrain:
        X_train = df[feature_cols].reset_index(drop=True)
        y_train = df[target_col].reset_index(drop=True)
        X_val = df[val_mask][feature_cols].reset_index(drop=True)
        y_val = df[val_mask][target_col].reset_index(drop=True)
    else:
        X_train = df[train_mask][feature_cols].reset_index(drop=True)
        y_train = df[train_mask][target_col].reset_index(drop=True)
        X_val = df[val_mask][feature_cols].reset_index(drop=True)
        y_val = df[val_mask][target_col].reset_index(drop=True)
        
    capacity = CAPACITY_KWH[group_num]
    
    # Load Optuna best quantile params
    optuna_path = 'data/optuna_best_quantile_params.json'
    lgb_base_params = {
        'learning_rate': 0.05,
        'num_leaves': 63,
        'max_depth': -1,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'min_data_in_leaf': 150,
        'random_state': 42,
        'verbosity': -1
    }
    
    if os.path.exists(optuna_path):
        try:
            with open(optuna_path, 'r') as f:
                optuna_data = json.load(f)
            g_opt = optuna_data.get(str(group_num), {})
            best_params = g_opt.get('params', {})
            
            # Update LightGBM parameters from tuned dict
            for k in ['num_leaves', 'min_data_in_leaf', 'feature_fraction', 'bagging_fraction']:
                if k in best_params:
                    lgb_base_params[k] = best_params[k]
                    
            # Overwrite lam with best tuned lambda
            if 'lam' in best_params:
                lam = best_params['lam']
                print(f"    - Loaded tuned Lambda (λ) = {lam:.4f}")
        except Exception as e:
            print(f"    - Warning: Failed to parse Optuna params. ({e})")
            
    os.makedirs('models_quantile', exist_ok=True)
    suffix = "final" if retrain else "holdout"
    
    # -----------------------------------------------
    # 1. LightGBM Quantile Training (Loop)
    # -----------------------------------------------
    print("  * Training LightGBM Quantiles...")
    pred_lgb = np.zeros((len(X_val), len(QUANTILES)))
    
    lgb_train_data = lgb.Dataset(X_train, y_train)
    lgb_val_data = lgb.Dataset(X_val, y_val, reference=lgb_train_data)
    
    for q_idx, q in enumerate(QUANTILES):
        q_str = f"{q:.2f}"
        print(f"    - Training quantile {q_str} ({q_idx+1}/{len(QUANTILES)})...", flush=True)
        
        lgb_params = lgb_base_params.copy()
        lgb_params['objective'] = 'quantile'
        lgb_params['alpha'] = q
        lgb_params['metric'] = 'quantile'
        lgb_params['learning_rate'] = 0.05
        lgb_params['n_estimators'] = 1000
        lgb_params['num_threads'] = 12
        
        # Train model
        lgb_model = lgb.train(
            lgb_params,
            lgb_train_data,
            valid_sets=[lgb_val_data],
            callbacks=[lgb.early_stopping(100, verbose=False)]
        )
        
        pred_lgb[:, q_idx] = lgb_model.predict(X_val, num_iteration=lgb_model.best_iteration)
        
        # Save each quantile model
        with open(f"models_quantile/lgb_group{group_num}_q{round(q, 2)}_{suffix}.pkl", 'wb') as f:
            pickle.dump(lgb_model, f)
            
    pred_lgb = np.sort(pred_lgb, axis=1)
    
    # -----------------------------------------------
    # 2. Decision Making
    # -----------------------------------------------
    qmat_ensemble = pred_lgb
    
    print("  * Optimizing Point Predictions via decide_lam...")
    final_preds = np.clip(decide_lam(qmat_ensemble, capacity, lam), 0, capacity)
    
    # Calculate Metrics
    score, one_minus_nmae, ficr = calculate_group_metric(y_val.values, final_preds, capacity)
    print(f"\n  [Holdout Evaluation - Group {group_num}]")
    print(f"    1-NMAE: {one_minus_nmae:.5f}")
    print(f"    FICR  : {ficr:.5f}")
    print(f"    Score : {score:.5f}")
    
    # Save validation metadata
    if not retrain:
        np.savez_compressed(
            f"data/oof_preds_quantile_group{group_num}.npz",
            y_true=y_val.values,
            qmat=qmat_ensemble,
            pred=final_preds,
            capacity=capacity
        )
        
    return {
        'score': score,
        'one_minus_nmae': one_minus_nmae,
        'ficr': ficr
    }

def main():
    parser = argparse.ArgumentParser(description="BARAM 2026 Quantile & Expected Value Decision Pipeline")
    parser.add_argument('--cleansed', action='store_true', default=True)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--retrain', action='store_true')
    parser.add_argument('--lam', type=float, default=1.5)
    args = parser.parse_args()
    
    results = {}
    for g in [1, 2, 3]:
        res = train_and_evaluate_group(
            group_num=g,
            use_cleansed=args.cleansed,
            use_gpu=args.gpu,
            retrain=args.retrain,
            lam=args.lam
        )
        if res:
            results[g] = res
            
    if len(results) == 3 and not args.retrain:
        avg_score = np.mean([r['score'] for r in results.values()])
        avg_nmae = np.mean([r['one_minus_nmae'] for r in results.values()])
        avg_ficr = np.mean([r['ficr'] for r in results.values()])
        
        print(f"\n{'='*60}")
        print(f"  Quantile Holdout CV Summary (2024)")
        print(f"{'='*60}")
        print(f"  Mean 1-NMAE: {avg_nmae:.5f}")
        print(f"  Mean FICR  : {avg_ficr:.5f}")
        print(f"  Mean Score : {avg_score:.5f}")

if __name__ == '__main__':
    main()
