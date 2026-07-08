import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import pickle
import argparse
import json
from sklearn.model_selection import KFold

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import calculate_group_metric, log_experiment_result

CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

# Grid Search를 통해 탐색된 각 그룹별 FICR(정산금) 최적화 보정 상수
POST_PROCESS_PARAMS = {
    1: {'alpha': 1.360, 'beta': 30.0},
    2: {'alpha': 1.360, 'beta': 0.0},
    3: {'alpha': 1.475, 'beta': 20.0}
}

def apply_gaussian_augmentation(train_df, group_num, noise_std=0.3):
    df_aug = train_df.copy()
    
    wind_cols = [c for c in df_aug.columns if ('_ws' in c) or ('_wind_speed' in c) or ('_WS' in c)]
    for ws_col in wind_cols:
        noise = np.random.normal(0, noise_std, size=len(df_aug))
        df_aug[ws_col] = df_aug[ws_col] + noise
        df_aug[ws_col] = np.clip(df_aug[ws_col], 0, None)
        
    if 'ldaps_ldaps_ws_10m' in df_aug.columns:
        df_aug['ldaps_ws_10m_sq'] = df_aug['ldaps_ldaps_ws_10m'] ** 2
        df_aug['ldaps_ws_10m_cub'] = df_aug['ldaps_ldaps_ws_10m'] ** 3
        
    if 'gfs_gfs_ws_100m' in df_aug.columns:
        df_aug['gfs_ws_100m_sq'] = df_aug['gfs_gfs_ws_100m'] ** 2
        df_aug['gfs_ws_100m_cub'] = df_aug['gfs_gfs_ws_100m'] ** 3
        
    if 'ldaps_density' in df_aug.columns and 'ldaps_ldaps_ws_10m' in df_aug.columns:
        df_aug['ldaps_power_10m'] = df_aug['ldaps_density'] * (df_aug['ldaps_ldaps_ws_10m'] ** 3)
        
    if 'gfs_density' in df_aug.columns and 'gfs_gfs_ws_100m' in df_aug.columns:
        df_aug['gfs_power_100m'] = df_aug['gfs_density'] * (df_aug['gfs_gfs_ws_100m'] ** 3)
        
    augmented_df = pd.concat([train_df, df_aug], ignore_index=True)
    return augmented_df

def get_loss_params(loss_name, use_gpu=False):
    """
    선택된 손실 함수명(rmse, mae, mape)에 맞춰 각 모델의 파라미터를 세팅합니다.
    """
    lgb_obj, lgb_metric = 'regression_l1', 'mae'
    xgb_obj, xgb_metric = 'reg:absoluteerror', 'mae'
    cb_loss, cb_metric = 'MAE', 'MAE'
    
    if loss_name == 'rmse':
        lgb_obj, lgb_metric = 'regression', 'rmse'
        xgb_obj, xgb_metric = 'reg:squarederror', 'rmse'
        cb_loss, cb_metric = 'RMSE', 'RMSE'
    elif loss_name == 'mape':
        lgb_obj, lgb_metric = 'mape', 'mape'
        xgb_obj, xgb_metric = 'reg:absoluteerror', 'mape'
        cb_loss, cb_metric = 'MAPE', 'MAPE'
        
    lgb_params = {
        'objective': lgb_obj,
        'metric': lgb_metric,
        'learning_rate': 0.01,
        'num_leaves': 31,
        'max_depth': -1,
        'min_data_in_leaf': 20,
        'bagging_fraction': 0.8,
        'feature_fraction': 0.8,
        'bagging_freq': 1,
        'verbosity': -1,
        'random_state': 42,
        'n_estimators': 5000
    }
    
    xgb_params = {
        'objective': xgb_obj,
        'eval_metric': xgb_metric,
        'learning_rate': 0.01,
        'max_depth': 6,
        'min_child_weight': 20,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'random_state': 42,
        'n_estimators': 5000,
        'early_stopping_rounds': 1000
    }
    if use_gpu:
        xgb_params['tree_method'] = 'hist'
        xgb_params['device'] = 'cuda'
        
    cb_params = {
        'loss_function': cb_loss,
        'eval_metric': cb_metric,
        'learning_rate': 0.02,
        'depth': 6,
        'random_seed': 42,
        'n_estimators': 5000,
        'early_stopping_rounds': 1000,
        'verbose': False
    }
    if use_gpu:
        cb_params['task_type'] = 'GPU'
        
    return lgb_params, xgb_params, cb_params

def train_and_evaluate_group_kfold(group_num, loss_name='mae', use_cleansed=False, augment=False, noise_std=0.3, use_gpu=False, n_splits=5):
    print(f"\n==================== Training Group {group_num} (K-Fold CV) ====================")
    print(f"  * Loss: {loss_name.upper()}, Folds: {n_splits}")
    
    prefix = "cleansed_" if use_cleansed else ""
    train_path = f"data/{prefix}group{group_num}_train.csv"
    if not os.path.exists(train_path):
        print(f"Error: {train_path} does not exist. Please run preprocess.py first.")
        return None
        
    df = pd.read_csv(train_path)
    target_col = f"kpx_group_{group_num}"
    
    # 결측치 제거
    df = df.dropna(subset=[target_col]).reset_index(drop=True)
    df['forecast_kst_dtm'] = pd.to_datetime(df['forecast_kst_dtm'])
    
    exclude_cols = ['forecast_kst_dtm', target_col]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    
    X = df[feature_cols]
    y = df[target_col]
    
    # K-Fold 교차 검증 구성
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    # Out-of-Fold (OOF) 예측 결과 저장소
    oof_lgb = np.zeros(len(df))
    oof_xgb = np.zeros(len(df))
    oof_cb = np.zeros(len(df))
    
    # 각 폴드별 모델 저장용 폴더
    os.makedirs('models', exist_ok=True)
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        print(f"\n  >>> Fold {fold + 1} / {n_splits} Training...")
        X_train, y_train = X.iloc[train_idx].reset_index(drop=True), y.iloc[train_idx].reset_index(drop=True)
        X_val, y_val = X.iloc[val_idx].reset_index(drop=True), y.iloc[val_idx].reset_index(drop=True)
        
        # 가우시안 노이즈 증강
        if augment:
            train_augmented = pd.concat([X_train, y_train], axis=1)
            train_augmented = apply_gaussian_augmentation(train_augmented, group_num, noise_std=noise_std)
            X_train = train_augmented[feature_cols]
            y_train = train_augmented[target_col]
            
        # 모델 파라미터 셋업
        lgb_params, xgb_params, cb_params = get_loss_params(loss_name, use_gpu=use_gpu)
        
        # 💡 [Optuna 최적 하이퍼파라미터 동적 로드]
        optuna_path = 'data/optuna_best_params.json'
        if os.path.exists(optuna_path):
            try:
                with open(optuna_path, 'r') as f:
                    optuna_data = json.load(f)
                
                # 저장된 파라미터의 loss와 현재 실행하려는 loss가 같을 때만 매핑
                if optuna_data.get('loss_name') == loss_name:
                    g_opt = optuna_data.get('params', {}).get(str(group_num), {})
                    if 'lgb' in g_opt:
                        lgb_params.update(g_opt['lgb'])
                    if 'xgb' in g_opt:
                        xgb_params.update(g_opt['xgb'])
                    if 'cb' in g_opt:
                        cb_params.update(g_opt['cb'])
                        cb_params['loss_function'] = 'RMSE' if loss_name == 'rmse' else ('MAPE' if loss_name == 'mape' else 'MAE')
                        if use_gpu:
                            cb_params['task_type'] = 'GPU'
            except Exception as e:
                print(f"    - Warning: Failed to parse Optuna params json. ({e})")
        
        # LightGBM 학습
        lgb_model = lgb.LGBMRegressor(**lgb_params)
        lgb_callbacks = [lgb.early_stopping(stopping_rounds=800, verbose=False)]
        lgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=lgb_callbacks
        )
        oof_lgb[val_idx] = np.clip(lgb_model.predict(X_val), 0, None)
        
        # XGBoost 학습
        xgb_model = xgb.XGBRegressor(**xgb_params)
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )
        oof_xgb[val_idx] = np.clip(xgb_model.predict(X_val), 0, None)
        
        # CatBoost 학습
        cb_model = CatBoostRegressor(**cb_params)
        cb_model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            use_best_model=True
        )
        oof_cb[val_idx] = np.clip(cb_model.predict(X_val), 0, None)
        
        # 각 폴드별 모델 디스크 저장
        with open(f"models/lgb_group{group_num}_fold{fold}.pkl", 'wb') as f:
            pickle.dump(lgb_model, f)
        with open(f"models/xgb_group{group_num}_fold{fold}.pkl", 'wb') as f:
            pickle.dump(xgb_model, f)
        with open(f"models/cb_group{group_num}_fold{fold}.pkl", 'wb') as f:
            pickle.dump(cb_model, f)
            
    # 3-way OOF 앙상블 생성
    oof_ensemble = (oof_lgb + oof_xgb + oof_cb) / 3.0
    
    # 후처리 최적화 보정 파라미터 적용
    pp = POST_PROCESS_PARAMS[group_num]
    oof_ensemble_scaled = oof_ensemble * pp['alpha'] + pp['beta']
    
    capacity = CAPACITY_KWH[group_num]
    oof_ensemble_scaled = np.clip(oof_ensemble_scaled, 0, capacity)
    oof_lgb = np.clip(oof_lgb, 0, capacity)
    oof_xgb = np.clip(oof_xgb, 0, capacity)
    oof_cb = np.clip(oof_cb, 0, capacity)
    
    # 성능 집계
    _, lgb_nmae, lgb_ficr = calculate_group_metric(y, oof_lgb, capacity)
    _, xgb_nmae, xgb_ficr = calculate_group_metric(y, oof_xgb, capacity)
    _, cb_nmae, cb_ficr = calculate_group_metric(y, oof_cb, capacity)
    
    score, one_minus_nmae, ficr = calculate_group_metric(y, oof_ensemble_scaled, capacity)
    
    print(f"\n[OOF Valid Summary - Group {group_num} ({loss_name.upper()} {n_splits}-Fold)]")
    print(f"  * LightGBM - 1-NMAE: {lgb_nmae:.5f}, FICR: {lgb_ficr:.5f}")
    print(f"  * XGBoost  - 1-NMAE: {xgb_nmae:.5f}, FICR: {xgb_ficr:.5f}")
    print(f"  * CatBoost - 1-NMAE: {cb_nmae:.5f}, FICR: {cb_ficr:.5f}")
    print(f"  * Ensemble - 1-NMAE: {one_minus_nmae:.5f}, FICR: {ficr:.5f}")
    print(f"  * OOF Score: {score:.5f}")
    
    # 후처리 튜닝에 사용할 수 있도록 예측 OOF값 디스크 임시 저장 (Grid Search 스크립트 연계용)
    os.makedirs('data', exist_ok=True)
    np.savez(f"data/oof_preds_group{group_num}.npz", y_true=y.values, y_pred=oof_ensemble, capacity=capacity)
    
    return {
        'score': score,
        'one_minus_nmae': one_minus_nmae,
        'ficr': ficr
    }

def main():
    parser = argparse.ArgumentParser(description="K-Fold Cross Validation for BARAM 2026.")
    parser.add_argument('--model-name', type=str, default="LGB + XGB + CatBoost (KFold)", help="Name of the model framework")
    parser.add_argument('--features', type=str, default="All Physics + Lags + 3-way K-Fold", help="Description of features used")
    parser.add_argument('--notes', type=str, default="TPE optimized GBDTs with K-Fold Ensemble", help="Notes or next steps for the run")
    parser.add_argument('--log-file', type=str, default="experiment_log.md", help="Path to markdown experiment log file")
    parser.add_argument('--cleansed', action='store_true', help="Use cleansed train dataset")
    parser.add_argument('--augment', action='store_true', help="Apply gaussian noise augmentation to training sets")
    parser.add_argument('--noise-std', type=float, default=0.3, help="Standard deviation of gaussian noise for wind speed")
    parser.add_argument('--gpu', action='store_true', help="Enable GPU acceleration for XGBoost and CatBoost")
    parser.add_argument('--loss', type=str, default='mae', choices=['rmse', 'mae', 'mape'], help="Loss function for training")
    parser.add_argument('--folds', type=int, default=5, help="Number of K-Fold cross validation splits")
    args = parser.parse_args()

    results = {}
    for g in [1, 2, 3]:
        res = train_and_evaluate_group_kfold(
            group_num=g,
            loss_name=args.loss,
            use_cleansed=args.cleansed,
            augment=args.augment,
            noise_std=args.noise_std,
            use_gpu=args.gpu,
            n_splits=args.folds
        )
        if res:
            results[g] = res
            
    if len(results) == 3:
        avg_score = np.mean([r['score'] for r in results.values()])
        avg_nmae = np.mean([r['one_minus_nmae'] for r in results.values()])
        avg_ficr = np.mean([r['ficr'] for r in results.values()])
        print("\n==================== K-Fold CV Validation Summary ====================")
        print(f"Mean 1-NMAE: {avg_nmae:.5f}")
        print(f"Mean FICR  : {avg_ficr:.5f}")
        print(f"Mean Score : {avg_score:.5f}")
        
        # 자동 실험 로그 기록 호출
        log_experiment_result(
            log_filepath=args.log_file,
            model_name=args.model_name,
            features_desc=args.features,
            group_results=results,
            notes=f"Loss: {args.loss.upper()}, CV: {args.folds}-Folds, {args.notes}"
        )

if __name__ == '__main__':
    main()
