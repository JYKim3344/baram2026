import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor
import pickle
import argparse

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
    1: {'alpha': 1.03, 'beta': 300.0},
    2: {'alpha': 1.00, 'beta': 300.0},
    3: {'alpha': 1.05, 'beta': 260.0}
}

def plot_learning_curves(group_num, lgb_evals, xgb_evals):
    os.makedirs('reports', exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    ax = axes[0]
    if 'training' in lgb_evals and 'valid_1' in lgb_evals:
        train_loss = lgb_evals['training']['l1']
        valid_loss = lgb_evals['valid_1']['l1']
        ax.plot(train_loss, label='Train MAE (L1)', color='blue')
        ax.plot(valid_loss, label='Valid MAE (L1)', color='orange')
        ax.set_title(f'Group {group_num} - LightGBM Learning Curve')
        ax.set_xlabel('Iterations (Trees)')
        ax.set_ylabel('Loss (MAE - kWh)')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)
        
    ax = axes[1]
    if 'validation_0' in xgb_evals and 'validation_1' in xgb_evals:
        train_loss = xgb_evals['validation_0']['mae']
        valid_loss = xgb_evals['validation_1']['mae']
        ax.plot(train_loss, label='Train MAE', color='blue')
        ax.plot(valid_loss, label='Valid MAE', color='orange')
        ax.set_title(f'Group {group_num} - XGBoost Learning Curve')
        ax.set_xlabel('Iterations (Trees)')
        ax.set_ylabel('Loss (MAE - kWh)')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.6)
        
    plt.tight_layout()
    save_path = f"reports/learning_curve_group{group_num}.png"
    plt.savefig(save_path, dpi=150)
    plt.close()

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

def train_and_evaluate_group(group_num, use_cleansed=False, augment=False, noise_std=0.3, use_gpu=False):
    print(f"\n==================== Training Group {group_num} ====================")
    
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
    
    # Train / Valid 세트 분할 (2024년 Holdout)
    train_df = df[df['forecast_kst_dtm'] < '2024-01-01 00:00:00'].reset_index(drop=True)
    valid_df = df[df['forecast_kst_dtm'] >= '2024-01-01 00:00:00'].reset_index(drop=True)
    
    if augment:
        train_df = apply_gaussian_augmentation(train_df, group_num, noise_std=noise_std)
        
    print(f"Train size: {train_df.shape[0]}, Valid size: {valid_df.shape[0]}")
    
    exclude_cols = ['forecast_kst_dtm', target_col]
    feature_cols = [c for c in df.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])]
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_valid = valid_df[feature_cols]
    y_valid = valid_df[target_col]
    
    # 1. LightGBM 모델 정의 및 학습
    lgb_params = {
        'objective': 'regression_l1',
        'metric': 'mae',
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
    
    lgb_model = lgb.LGBMRegressor(**lgb_params)
    lgb_callbacks = [lgb.early_stopping(stopping_rounds=1000, verbose=False)]
    
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_valid, y_valid)],
        callbacks=lgb_callbacks
    )
    lgb_evals = lgb_model.evals_result_
    
    # 2. XGBoost 모델 정의 및 학습
    xgb_params = {
        'objective': 'reg:absoluteerror',
        'eval_metric': 'mae',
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
        print("  * GPU acceleration is enabled for XGBoost.")
        
    xgb_model = xgb.XGBRegressor(**xgb_params)
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_valid, y_valid)],
        verbose=False
    )
    xgb_evals = xgb_model.evals_result()
    
    # 💡 3. CatBoost 모델 정의 및 학습
    cb_params = {
        'loss_function': 'MAE',
        'eval_metric': 'MAE',
        'learning_rate': 0.01,
        'depth': 6,
        'random_seed': 42,
        'n_estimators': 5000,
        'early_stopping_rounds': 1000,
        'verbose': False
    }
    
    # ⚠️ 중요: CatBoost GPU MAE 최적화에는 심각한 수렴 오류(Convergence Issue)가 있습니다.
    # 따라서 속도가 빠르고 수렴도가 보장되는 CPU 학습으로 무조건 고정합니다.
    print("  * CatBoost is forced to train on CPU to ensure proper MAE convergence.")
        
    cb_model = CatBoostRegressor(**cb_params)
    cb_model.fit(
        X_train, y_train,
        eval_set=(X_valid, y_valid),
        use_best_model=True
    )
    
    # 학습 곡선 시각화 그래프 저장 호출 (LGBM, XGBoost만)
    plot_learning_curves(group_num, lgb_evals, xgb_evals)
    
    # 4. 검증 세트 예측 및 3-way 앙상블 평가 (단순 평균)
    lgb_preds = np.clip(lgb_model.predict(X_valid), 0, None)
    xgb_preds = np.clip(xgb_model.predict(X_valid), 0, None)
    cb_preds = np.clip(cb_model.predict(X_valid), 0, None)
    
    # LGBM + XGB + CatBoost 3개 앙상블
    ensemble_preds = (lgb_preds + xgb_preds + cb_preds) / 3.0
    
    # 후처리 최적화 보정 파라미터 적용
    pp = POST_PROCESS_PARAMS[group_num]
    ensemble_preds_scaled = ensemble_preds * pp['alpha'] + pp['beta']
    
    capacity = CAPACITY_KWH[group_num]
    ensemble_preds_scaled = np.clip(ensemble_preds_scaled, 0, capacity)
    lgb_preds = np.clip(lgb_preds, 0, capacity)
    xgb_preds = np.clip(xgb_preds, 0, capacity)
    cb_preds = np.clip(cb_preds, 0, capacity)
    
    # 각 단일 모델들 성능 측정
    _, lgb_nmae, lgb_ficr = calculate_group_metric(y_valid, lgb_preds, capacity)
    _, xgb_nmae, xgb_ficr = calculate_group_metric(y_valid, xgb_preds, capacity)
    _, cb_nmae, cb_ficr = calculate_group_metric(y_valid, cb_preds, capacity)
    
    # 3-way 앙상블 성능 측정
    score, one_minus_nmae, ficr = calculate_group_metric(y_valid, ensemble_preds_scaled, capacity)
    
    print(f"[Valid Metric - Group {group_num} (3-way Tuned)]")
    print(f"  * LightGBM - 1-NMAE: {lgb_nmae:.5f}, FICR: {lgb_ficr:.5f}")
    print(f"  * XGBoost  - 1-NMAE: {xgb_nmae:.5f}, FICR: {xgb_ficr:.5f}")
    print(f"  * CatBoost - 1-NMAE: {cb_nmae:.5f}, FICR: {cb_ficr:.5f}")
    print(f"  * Ensemble - 1-NMAE: {one_minus_nmae:.5f}, FICR: {ficr:.5f}")
    print(f"  * Total Score: {score:.5f}")
    
    # 5. 전체 데이터로 최종 Retrain
    print(f"Retraining final models on all data (2022~2024)...")
    X_all = df[feature_cols]
    y_all = df[target_col]
    
    if augment:
        augmented_all = apply_gaussian_augmentation(df, group_num, noise_std=noise_std)
        X_all = augmented_all[feature_cols]
        y_all = augmented_all[target_col]
        
    # LightGBM Retrain
    lgb_best_iter = lgb_model.best_iteration_ if lgb_model.best_iteration_ > 0 else 1000
    lgb_params['n_estimators'] = int(lgb_best_iter * 1.1)
    final_lgb = lgb.LGBMRegressor(**lgb_params)
    final_lgb.fit(X_all, y_all)
    
    # XGBoost Retrain
    xgb_best_iter = xgb_model.best_iteration if xgb_model.best_iteration > 0 else 1000
    xgb_params.pop('early_stopping_rounds', None)
    xgb_params['n_estimators'] = int(xgb_best_iter * 1.1)
    final_xgb = xgb.XGBRegressor(**xgb_params)
    final_xgb.fit(X_all, y_all)
    
    # CatBoost Retrain
    cb_best_iter = cb_model.get_best_iteration() if cb_model.get_best_iteration() > 0 else 1000
    cb_params.pop('early_stopping_rounds', None)
    cb_params['n_estimators'] = int(cb_best_iter * 1.1)
    final_cb = CatBoostRegressor(**cb_params)
    final_cb.fit(X_all, y_all)
    
    # 모델 저장
    os.makedirs('models', exist_ok=True)
    with open(f"models/lgb_group{group_num}.pkl", 'wb') as f:
        pickle.dump(final_lgb, f)
    with open(f"models/xgb_group{group_num}.pkl", 'wb') as f:
        pickle.dump(final_xgb, f)
    with open(f"models/cb_group{group_num}.pkl", 'wb') as f:
        pickle.dump(final_cb, f)
        
    print(f"Final models saved for Group {group_num}")
    
    return {
        'score': score,
        'one_minus_nmae': one_minus_nmae,
        'ficr': ficr
    }

def main():
    parser = argparse.ArgumentParser(description="Train and log BARAM 2026 Model results.")
    parser.add_argument('--model-name', type=str, default="LightGBM + XGBoost + CatBoost", help="Name of the model framework")
    parser.add_argument('--features', type=str, default="All Physics + Lags + 3-way Ensemble", help="Description of features used")
    parser.add_argument('--notes', type=str, default="3-way GBDTs Ensemble (XGB: GPU, CB: CPU)", help="Notes or next steps for the run")
    parser.add_argument('--log-file', type=str, default="experiment_log.md", help="Path to markdown experiment log file")
    parser.add_argument('--cleansed', action='store_true', help="Use cleansed train dataset")
    parser.add_argument('--augment', action='store_true', help="Apply gaussian noise augmentation to training sets")
    parser.add_argument('--noise-std', type=float, default=0.3, help="Standard deviation of gaussian noise for wind speed")
    parser.add_argument('--gpu', action='store_true', help="Enable GPU acceleration for XGBoost")
    args = parser.parse_args()

    results = {}
    for g in [1, 2, 3]:
        res = train_and_evaluate_group(g, use_cleansed=args.cleansed, augment=args.augment, noise_std=args.noise_std, use_gpu=args.gpu)
        if res:
            results[g] = res
            
    if len(results) == 3:
        avg_score = np.mean([r['score'] for r in results.values()])
        avg_nmae = np.mean([r['one_minus_nmae'] for r in results.values()])
        avg_ficr = np.mean([r['ficr'] for r in results.values()])
        print("\n==================== Validation Summary (3-way Ensemble) ====================")
        print(f"Mean 1-NMAE: {avg_nmae:.5f}")
        print(f"Mean FICR  : {avg_ficr:.5f}")
        print(f"Mean Score : {avg_score:.5f}")
        
        # 자동 실험 로그 기록 호출
        log_experiment_result(
            log_filepath=args.log_file,
            model_name=args.model_name,
            features_desc=args.features,
            group_results=results,
            notes=args.notes
        )

if __name__ == '__main__':
    main()
