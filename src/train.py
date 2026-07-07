import os
import sys
import pandas as pd
import numpy as np
import lightgbm as lgb
import xgboost as xgb
import pickle
import argparse

# 윈도우 환경 및 백그라운드 저장을 위해 Agg 백엔드 사용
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

def plot_learning_curves(group_num, lgb_evals, xgb_evals):
    """
    각 그룹별 LightGBM 및 XGBoost의 학습 곡선(Learning Curve)을 그려 reports 폴더에 저장합니다.
    """
    os.makedirs('reports', exist_ok=True)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. LightGBM 학습 곡선
    # lgb_evals 구조: {'training': {'l1': [...]}, 'valid_1': {'l1': [...]}}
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
        
    # 2. XGBoost 학습 곡선
    # xgb_evals 구조: {'validation_0': {'mae': [...]}, 'validation_1': {'mae': [...]}}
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
    print(f"Learning curve plot saved to {save_path}")

def train_and_evaluate_group(group_num):
    print(f"\n==================== Training Group {group_num} ====================")
    
    train_path = f"data/group{group_num}_train.csv"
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
    
    # Train과 Valid 모두 학습 곡선을 그릴 수 있도록 eval_set 설정
    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_valid, y_valid)],
        callbacks=lgb_callbacks
    )
    # 평가지표 추출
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
    
    xgb_model = xgb.XGBRegressor(**xgb_params)
    # Train과 Valid 모두 학습 곡선을 그릴 수 있도록 eval_set 설정
    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_valid, y_valid)],
        verbose=False
    )
    # 평가지표 추출
    xgb_evals = xgb_model.evals_result()
    
    # 학습 곡선 시각화 그래프 저장 호출
    plot_learning_curves(group_num, lgb_evals, xgb_evals)
    
    # 3. 검증 세트 예측 및 앙상블 평가 (단순 평균)
    lgb_preds = np.clip(lgb_model.predict(X_valid), 0, None)
    xgb_preds = np.clip(xgb_model.predict(X_valid), 0, None)
    
    ensemble_preds = 0.5 * lgb_preds + 0.5 * xgb_preds
    
    capacity = CAPACITY_KWH[group_num]
    
    # 단일 모델들 성능 측정
    _, lgb_nmae, lgb_ficr = calculate_group_metric(y_valid, lgb_preds, capacity)
    _, xgb_nmae, xgb_ficr = calculate_group_metric(y_valid, xgb_preds, capacity)
    
    # 앙상블 성능 측정
    score, one_minus_nmae, ficr = calculate_group_metric(y_valid, ensemble_preds, capacity)
    
    print(f"[Valid Metric - Group {group_num}]")
    print(f"  * LightGBM - 1-NMAE: {lgb_nmae:.5f}, FICR: {lgb_ficr:.5f}")
    print(f"  * XGBoost  - 1-NMAE: {xgb_nmae:.5f}, FICR: {xgb_ficr:.5f}")
    print(f"  * Ensemble - 1-NMAE: {one_minus_nmae:.5f}, FICR: {ficr:.5f}")
    print(f"  * Total Score: {score:.5f}")
    
    # 4. 전체 데이터로 최종 Retrain
    print(f"Retraining final models on all data (2022~2024)...")
    X_all = df[feature_cols]
    y_all = df[target_col]
    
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
    
    # 모델 저장
    os.makedirs('models', exist_ok=True)
    with open(f"models/lgb_group{group_num}.pkl", 'wb') as f:
        pickle.dump(final_lgb, f)
    with open(f"models/xgb_group{group_num}.pkl", 'wb') as f:
        pickle.dump(final_xgb, f)
        
    print(f"Final models saved for Group {group_num}")
    
    return {
        'score': score,
        'one_minus_nmae': one_minus_nmae,
        'ficr': ficr
    }

def main():
    parser = argparse.ArgumentParser(description="Train and log BARAM 2026 Model results with learning curves.")
    parser.add_argument('--model-name', type=str, default="LightGBM + XGBoost", help="Name of the model framework")
    parser.add_argument('--features', type=str, default="Wind Pow/Density + Time Cycle", help="Description of features used")
    parser.add_argument('--notes', type=str, default="Learning curve visualization check", help="Notes or next steps for the run")
    parser.add_argument('--log-file', type=str, default="experiment_log.md", help="Path to markdown experiment log file")
    args = parser.parse_args()

    results = {}
    for g in [1, 2, 3]:
        res = train_and_evaluate_group(g)
        if res:
            results[g] = res
            
    if len(results) == 3:
        avg_score = np.mean([r['score'] for r in results.values()])
        avg_nmae = np.mean([r['one_minus_nmae'] for r in results.values()])
        avg_ficr = np.mean([r['ficr'] for r in results.values()])
        print("\n==================== Validation Summary (Ensemble) ====================")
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
