import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

# 경로 수정 및 모듈 임포트
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from preprocess import load_train_dataset, preprocess_forecast_data, CAPACITIES
from utils import official_metric

optuna.logging.set_verbosity(optuna.logging.WARNING)

TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
TEST_DIR = "/home/applemango/workspace/baram2026/open_origin/test"
ORIGIN_DIR = "/home/applemango/workspace/baram2026/open_origin"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/saved_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def main():
    print("==================== Phase 2: Start XGBoost Baseline Joint Tuning & Inference ====================")
    
    # 1. 훈련 데이터 로드 (이상치 셧다운 보존: drop_anomalies=False)
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=False)
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'])
    
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    
    best_params_dict = {}
    validation_summary = {}
    
    # 각 그룹별 튜닝 및 학습 진행
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        print(f"\n>>> Tuning & Training for {target_col}...")
        
        # 타깃 결측치 제거
        df_group = df.dropna(subset=[target_col]).reset_index(drop=True)
        capacity = CAPACITIES[target_col]
        
        # Holdout 분할 (2024년 1월 1일 기준)
        train_mask = df_group['kst_dtm'] < '2024-01-01 00:00:00'
        val_mask = df_group['kst_dtm'] >= '2024-01-01 00:00:00'
        
        X_train = df_group.loc[train_mask, feature_cols].reset_index(drop=True)
        y_train = df_group.loc[train_mask, target_col].reset_index(drop=True)
        X_val = df_group.loc[val_mask, feature_cols].reset_index(drop=True)
        y_val = df_group.loc[val_mask, target_col].reset_index(drop=True)
        
        # 피처 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # 1차 스케일러 저장 (검증 복원용)
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_tuned.pkl"), 'wb') as f:
            pickle.dump(scaler, f)
            
        # --- Optuna Objective (대회 Score 극대화) ---
        def objective(trial):
            params = {
                'objective': 'reg:absoluteerror',
                'eval_metric': 'mae',
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.15),
                'max_depth': trial.suggest_int('max_depth', 4, 10),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 15),
                'reg_alpha': trial.suggest_float('reg_alpha', 0.0, 10.0),
                'reg_lambda': trial.suggest_float('reg_lambda', 0.0, 10.0),
                'n_estimators': 3000,
                'random_state': 42,
                'device': 'cuda',
                'tree_method': 'hist',
                'early_stopping_rounds': 200
            }
            
            model = xgb.XGBRegressor(**params)
            model.fit(
                X_train_scaled, y_train,
                eval_set=[(X_val_scaled, y_val)],
                verbose=False
            )
            
            preds = np.clip(model.predict(X_val_scaled), 0.0, capacity)
            
            score, _, _, _ = official_metric({target_col: y_val.values}, {target_col: preds}, {target_col: capacity})
            return score
            
        print("  * Running Optuna hyperparameter optimization (30 trials)...")
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=30)
        
        best_params = study.best_trial.params
        print(f"    - Best Score : {study.best_value:.5f}")
        best_params_dict[g] = best_params
        
        # 최적 파라미터 적용하여 Holdout 검증셋 평가
        opt_params = {
            'objective': 'reg:absoluteerror',
            'eval_metric': 'mae',
            'random_state': 42,
            'device': 'cuda',
            'tree_method': 'hist',
            'n_estimators': 3000,
            'early_stopping_rounds': 200
        }
        opt_params.update(best_params)
        
        val_model = xgb.XGBRegressor(**opt_params)
        val_model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_val_scaled, y_val)],
            verbose=False
        )
        
        val_preds = np.clip(val_model.predict(X_val_scaled), 0.0, capacity)
        
        score, one_minus_nmae, ficr, raw_nmae = official_metric({target_col: y_val.values}, {target_col: val_preds}, {target_col: capacity})
        
        mae = np.mean(np.abs(val_preds - y_val.values))
        rmse = np.sqrt(np.mean((val_preds - y_val.values) ** 2))
        
        non_zero_mask = y_val.values > 0.0
        mape = np.mean(np.abs(val_preds[non_zero_mask] - y_val.values[non_zero_mask]) / y_val.values[non_zero_mask]) * 100 if np.sum(non_zero_mask) > 0 else 0.0
        
        validation_summary[g] = {
            'score': score,
            'one_minus_nmae': one_minus_nmae,
            'ficr': ficr,
            'nmae': raw_nmae,
            'mae': mae,
            'rmse': rmse,
            'mape': mape
        }
        
        # --- 전체 데이터에 대해 최종 모델 재학습 (Retrain) ---
        print("  * Retraining final model on full 2022-2024 dataset...")
        X_full = df_group[feature_cols].reset_index(drop=True)
        y_full = df_group[target_col].reset_index(drop=True)
        
        scaler_full = StandardScaler()
        X_full_scaled = scaler_full.fit_transform(X_full)
        
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_full_tuned.pkl"), 'wb') as f:
            pickle.dump(scaler_full, f)
            
        best_iteration = val_model.best_iteration if val_model.best_iteration > 0 else 1200
        
        final_params = {
            'objective': 'reg:absoluteerror',
            'eval_metric': 'mae',
            'random_state': 42,
            'device': 'cuda',
            'tree_method': 'hist',
            'n_estimators': best_iteration
        }
        final_params.update(best_params)
        
        final_model = xgb.XGBRegressor(**final_params)
        final_model.fit(X_full_scaled, y_full, verbose=False)
        
        with open(os.path.join(MODEL_SAVE_DIR, f"xgb_tuned_group{g}.pkl"), 'wb') as f:
            pickle.dump(final_model, f)
        print(f"  * Saved tuned model & scaler for Group {g}.")
        
    # 최적 파라미터 백업 저장
    with open(os.path.join(MODEL_SAVE_DIR, 'xgb_tuned_best_params.json'), 'w') as f:
        json.dump(best_params_dict, f, indent=4)
        
    # 검증 전체 리포트 출력
    mean_score = np.mean([r['score'] for r in validation_summary.values()])
    mean_1_nmae = np.mean([r['one_minus_nmae'] for r in validation_summary.values()])
    mean_ficr = np.mean([r['ficr'] for r in validation_summary.values()])
    
    print("\n==================== [OFFICIAL VALIDATION SUMMARY - Phase 2 Tuned] ====================")
    print(f"★ 최종 평가 산식 총점 (Score)        : {mean_score*100:.4f} 점")
    print(f"  1) 평균 예측오차율 (1 - NMAE)       : {mean_1_nmae*100:.4f}% (NMAE: {(1.0 - mean_1_nmae)*100:.4f}%)")
    print(f"  2) 정산금획득률 (FICR)              : {mean_ficr*100:.4f}%")
    print("=========================================================================================")
    
    # -----------------------------------------------------------------
    # 최종 제출물 생성 (Inference)
    # -----------------------------------------------------------------
    print("\n==================== Start Tuned Model Inference ====================")
    sub_path = os.path.join(ORIGIN_DIR, "sample_submission.csv")
    df_sub = pd.read_csv(sub_path)
    df_sub['forecast_kst_dtm'] = pd.to_datetime(df_sub['forecast_kst_dtm'])
    
    df_ldaps_test = pd.read_csv(os.path.join(TEST_DIR, "ldaps_test.csv"))
    df_ldaps_test['forecast_kst_dtm'] = pd.to_datetime(df_ldaps_test['forecast_kst_dtm'])
    df_ldaps_hourly = df_ldaps_test.groupby('forecast_kst_dtm').mean(numeric_only=True).reset_index()
    
    df_ldaps_hourly = df_ldaps_hourly.rename(columns={'forecast_kst_dtm': 'kst_dtm'})
    df_ldaps_clean = preprocess_forecast_data(df_ldaps_hourly)
    df_ldaps_clean = df_ldaps_clean.rename(columns={'kst_dtm': 'forecast_kst_dtm'})
    
    df_features = pd.merge(df_sub[['forecast_kst_dtm']], df_ldaps_clean, on='forecast_kst_dtm', how='left')
    df_features[feature_cols] = df_features[feature_cols].interpolate(method='linear').bfill().ffill()
    
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        capacity = CAPACITIES[target_col]
        
        # 학습용 스케일러와 튜닝된 모델 가중치 복원
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_full_tuned.pkl"), 'rb') as f:
            scaler_full = pickle.load(f)
        with open(os.path.join(MODEL_SAVE_DIR, f"xgb_tuned_group{g}.pkl"), 'rb') as f:
            final_model = pickle.load(f)
            
        X_test = df_features[feature_cols].values
        X_test_scaled = scaler_full.transform(X_test)
        
        preds = final_model.predict(X_test_scaled)
        preds_clipped = np.clip(preds, 0.0, capacity)
        
        df_sub[target_col] = preds_clipped
        print(f"  * [Tuned Group {g}] Mean={preds_clipped.mean():.2f} kWh, Max={preds_clipped.max():.2f} kWh")
        
    out_path = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/submission_xgb_tuned.csv"
    df_sub.to_csv(out_path, index=False, encoding='utf-8')
    print(f"\n==================== Tuned Submission Saved to {out_path} ====================")

if __name__ == '__main__':
    main()
