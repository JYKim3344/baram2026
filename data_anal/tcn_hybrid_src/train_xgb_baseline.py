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
from preprocess import load_train_dataset, CAPACITIES
from utils import official_metric

optuna.logging.set_verbosity(optuna.logging.WARNING)

TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/saved_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def main():
    print("==================== Phase 2: Start XGBoost Baseline Tuning & Training ====================")
    
    # 1. 훈련 데이터 로드 (이상치 셧다운 보존: drop_anomalies=False)
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=False)
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'])
    
    # 기상 예보 및 물리 피처 컬럼 정의
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    
    best_params_dict = {}
    validation_summary = {}
    
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        print(f"\n>>> Tuning & Training for {target_col}...")
        
        # 타깃 결측치 제거 (특히 Group 3 2022년 결측 대비)
        df_group = df.dropna(subset=[target_col]).reset_index(drop=True)
        capacity = CAPACITIES[target_col]
        
        # Holdout 분할 (2024년 1월 1일 기준)
        train_mask = df_group['kst_dtm'] < '2024-01-01 00:00:00'
        val_mask = df_group['kst_dtm'] >= '2024-01-01 00:00:00'
        
        X_train = df_group.loc[train_mask, feature_cols].reset_index(drop=True)
        y_train = df_group.loc[train_mask, target_col].reset_index(drop=True)
        X_val = df_group.loc[val_mask, feature_cols].reset_index(drop=True)
        y_val = df_group.loc[val_mask, target_col].reset_index(drop=True)
        
        print(f"    - Train Samples: {len(X_train)} | Val Samples: {len(X_val)}")
        
        # 피처 스케일링
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # 스케일러 저장
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}.pkl"), 'wb') as f:
            pickle.dump(scaler, f)
            
        # --- Optuna Objective (대회 Score 극대화) ---
        def objective(trial):
            params = {
                'objective': 'reg:absoluteerror', # 대회 NMAE(절대오차) 지향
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
            
            # 예측값 클리핑 및 평가지표 계산
            preds = np.clip(model.predict(X_val_scaled), 0.0, capacity)
            
            # 메트릭 계산을 위한 구조 생성
            actual_dict = {target_col: y_val.values}
            pred_dict = {target_col: preds}
            
            score, _, _, _ = official_metric(actual_dict, pred_dict, {target_col: capacity})
            return score
            
        print("  * Optimizing hyperparameters (30 trials)...")
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=30)
        
        best_params = study.best_trial.params
        print(f"    - Best Score : {study.best_value:.5f}")
        print(f"    - Best Params: {best_params}")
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
        
        # 지표 산출
        actual_dict = {target_col: y_val.values}
        pred_dict = {target_col: val_preds}
        score, one_minus_nmae, ficr, raw_nmae = official_metric(actual_dict, pred_dict, {target_col: capacity})
        
        # 보조 지표 (RMSE, MAPE)
        mae = np.mean(np.abs(val_preds - y_val.values))
        rmse = np.sqrt(np.mean((val_preds - y_val.values) ** 2))
        
        # MAPE는 실제값이 0보다 클 때만 산출 (Zero division 방지)
        non_zero_mask = y_val.values > 0.0
        mape = np.mean(np.abs(val_preds[non_zero_mask] - y_val.values[non_zero_mask]) / y_val.values[non_zero_mask]) * 100 if np.sum(non_zero_mask) > 0 else 0.0
        
        print(f"  * Validation Results for Group {g}:")
        print(f"    - NMAE (Raw)   : {raw_nmae*100:.4f}%")
        print(f"    - 1-NMAE       : {one_minus_nmae*100:.4f}%")
        print(f"    - FICR         : {ficr*100:.4f}%")
        print(f"    - Total Score  : {score:.5f}")
        print(f"    - MAE          : {mae:.2f} kWh")
        print(f"    - RMSE         : {rmse:.2f} kWh")
        print(f"    - MAPE         : {mape:.2f}%")
        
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
        print("  * Retraining final baseline model on full dataset...")
        X_full = df_group[feature_cols].reset_index(drop=True)
        y_full = df_group[target_col].reset_index(drop=True)
        
        scaler_full = StandardScaler()
        X_full_scaled = scaler_full.fit_transform(X_full)
        
        # 최종 모델 및 스케일러 저장
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_full.pkl"), 'wb') as f:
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
        
        # 최종 가중치 저장
        with open(os.path.join(MODEL_SAVE_DIR, f"xgb_baseline_group{g}.pkl"), 'wb') as f:
            pickle.dump(final_model, f)
        print(f"  * Saved baseline model and scaler to {MODEL_SAVE_DIR}")
        
    # 최적 파라미터 저장
    with open(os.path.join(MODEL_SAVE_DIR, 'xgb_baseline_best_params.json'), 'w') as f:
        json.dump(best_params_dict, f, indent=4)
        
    # 전체 요약 리포트 출력
    mean_score = np.mean([r['score'] for r in validation_summary.values()])
    mean_1_nmae = np.mean([r['one_minus_nmae'] for r in validation_summary.values()])
    mean_ficr = np.mean([r['ficr'] for r in validation_summary.values()])
    mean_mae = np.mean([r['mae'] for r in validation_summary.values()])
    mean_rmse = np.mean([r['rmse'] for r in validation_summary.values()])
    mean_mape = np.mean([r['mape'] for r in validation_summary.values()])
    
    print("\n==================== Baseline Validation Summary ====================")
    print(f"  * Mean NMAE (10% filter)    : {(1.0 - mean_1_nmae)*100:.4f}%")
    print(f"  * Mean 1-NMAE               : {mean_1_nmae*100:.4f}%")
    print(f"  * Mean FICR                 : {mean_ficr*100:.4f}%")
    print(f"  * Mean Score                : {mean_score:.5f}")
    print(f"  * Mean MAE                  : {mean_mae:.2f} kWh")
    print(f"  * Mean RMSE                 : {mean_rmse:.2f} kWh")
    print(f"  * Mean MAPE                 : {mean_mape:.2f}%")
    print("=====================================================================")

if __name__ == '__main__':
    main()
