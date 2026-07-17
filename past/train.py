import os
import sys
import pickle
import json
import pandas as pd
import numpy as np
import optuna
import xgboost as xgb
from sklearn.preprocessing import MaxAbsScaler

# Optuna 로그 출력 최소화
optuna.logging.set_verbosity(optuna.logging.WARNING)

# src 폴더의 utils.py를 로드할 수 있도록 path 추가
sys.path.append(os.path.abspath('src'))
from utils import calculate_group_metric

# 각 KPX 그룹별 설비용량 (kWh)
CAPACITY_KWH = {
    1: 21600,
    2: 21600,
    3: 21000
}

# --- 1위 솔루션 특성 공학 함수 (Vectorized) ---

def clean_pressure(df, col_name, limit_high=1100.0):
    """
    기압 이상치 정제:
    hPa 단위로 변환 후, <= 850 hPa 혹은 >= limit_high hPa인 경우 1016.152817 hPa로 치환
    """
    if col_name not in df.columns:
        return df
    
    p_hpa = df[col_name] / 100.0
    p_hpa = np.where(p_hpa <= 850.0, 1016.152817, p_hpa)
    p_hpa = np.where(p_hpa >= limit_high, 1016.152817, p_hpa)
    
    df[col_name] = p_hpa * 100.0
    return df

def compute_air_density(pressure_pa, temp_k, rh_percent):
    """
    대기 밀도(Air Density) 계산
    """
    p_hpa = pressure_pa / 100.0
    temp_c = temp_k - 273.15
    
    e_s = 6.1078 * (10 ** ((7.5 * temp_c) / (temp_c + 237.3)))
    e = rh_percent * e_s
    p_dry = p_hpa - e
    
    p_dry = np.where(p_dry <= 0, 1e-6, p_dry)
    temp_c_nonzero = np.where(temp_c == 0, 1e-6, temp_c)
    
    rho = (p_dry / (287.058 * temp_c_nonzero)) + ((e / (287.058 * temp_c_nonzero)) * (1.0 - 0.378 * (e / p_dry)))
    return rho

def compute_absolute_humidity(temp_k, pressure_pa, rh_percent):
    """
    절대 습도(Absolute Humidity) 계산
    """
    p_hpa = pressure_pa / 100.0
    temp_c = temp_k - 273.15
    
    T = temp_c
    RH = 0.5
    alpha = ((17.27 * T) / (237.7 + T)) + np.log(RH)
    dew_point = (237.7 * alpha) / (17.27 - alpha)
    
    e_s = 6.112 * np.exp((17.67 * dew_point) / (dew_point + 243.5))
    e_a = e_s * (rh_percent / 100.0)
    
    T_K = T + 273.15
    e_a_Pa = e_a * 100.0
    rho_d = (p_hpa * 100.0) / (287.058 * T_K)
    rho_v = e_a_Pa / (461.495 * T_K)
    
    absolute_humidity = (rho_v / (rho_d + rho_v)) * 1000.0
    return absolute_humidity

def compute_air_pressure(pressure_pa, temp_k, rh_percent):
    """
    공기 분압(Air Pressure) 계산
    """
    p_hpa = pressure_pa / 100.0
    temp_c = temp_k - 273.15
    T_K = temp_c + 273.15
    
    e_s = 6.112 * np.exp((17.67 * temp_c) / (temp_c + 243.5))
    e = e_s * (rh_percent / 100.0)
    
    rho_d = (p_hpa * 100.0) / (287.058 * T_K)
    rho_v = (e * 100.0) / (461.495 * T_K)
    rho = rho_d + rho_v
    
    air_pressure = rho * 287.058 * T_K / 100.0
    return air_pressure

def apply_feature_engineering(df, is_train=True):
    df = df.copy()
    
    # 1. 기압 이상치 정제
    p_limit = 1100.0 if is_train else 1200.0
    df = clean_pressure(df, 'ldaps_surface_0_sp', limit_high=p_limit)
    df = clean_pressure(df, 'gfs_surface_0_sp', limit_high=p_limit)
    
    # 2. LDAPS 기반 파생 변수 계산
    if 'ldaps_surface_0_sp' in df.columns and 'ldaps_heightAboveGround_2_t' in df.columns and 'ldaps_heightAboveGround_2_r' in df.columns:
        df['ldaps_air_density_et'] = compute_air_density(
            df['ldaps_surface_0_sp'], df['ldaps_heightAboveGround_2_t'], df['ldaps_heightAboveGround_2_r']
        )
        df['ldaps_abs_humidity_et'] = compute_absolute_humidity(
            df['ldaps_heightAboveGround_2_t'], df['ldaps_surface_0_sp'], df['ldaps_heightAboveGround_2_r']
        )
        df['ldaps_air_pressure_et'] = compute_air_pressure(
            df['ldaps_surface_0_sp'], df['ldaps_heightAboveGround_2_t'], df['ldaps_heightAboveGround_2_r']
        )
        
    # 3. GFS 기반 파생 변수 계산
    if 'gfs_surface_0_sp' in df.columns and 'gfs_heightAboveGround_2_2t' in df.columns and 'gfs_heightAboveGround_2_2r' in df.columns:
        df['gfs_air_density_et'] = compute_air_density(
            df['gfs_surface_0_sp'], df['gfs_heightAboveGround_2_2t'], df['gfs_heightAboveGround_2_2r']
        )
        df['gfs_abs_humidity_et'] = compute_absolute_humidity(
            df['gfs_heightAboveGround_2_2t'], df['gfs_surface_0_sp'], df['gfs_heightAboveGround_2_2r']
        )
        df['gfs_air_pressure_et'] = compute_air_pressure(
            df['gfs_surface_0_sp'], df['gfs_heightAboveGround_2_2t'], df['gfs_heightAboveGround_2_2r']
        )
        
    df = df.ffill().bfill().fillna(0.0)
    return df

# --- 메인 학습 프로세스 ---

def main():
    print("==================== Start XGBoost Tuning & Training ====================")
    os.makedirs('past', exist_ok=True)
    
    best_params_dict = {}
    group_results = {}
    
    for g in [1, 2, 3]:
        print(f"\n>>> Processing KPX Group {g}...")
        train_path = f"data/cleansed_group{g}_train.csv"
        
        if not os.path.exists(train_path):
            print(f"Error: {train_path} not found. Please make sure data preprocessing is complete.")
            continue
            
        df = pd.read_csv(train_path)
        target_col = f"kpx_group_{g}"
        
        # Target NaN 행 제거
        df = df.dropna(subset=[target_col]).reset_index(drop=True)
        df['forecast_kst_dtm'] = pd.to_datetime(df['forecast_kst_dtm'])
        
        # 피처 엔지니어링 적용
        df_feats = apply_feature_engineering(df, is_train=True)
        
        exclude_cols = ['forecast_kst_dtm', target_col]
        feature_cols = [c for c in df_feats.columns if c not in exclude_cols and pd.api.types.is_numeric_dtype(df_feats[c])]
        
        # Holdout 분할 (2024년 Holdout)
        train_mask = df_feats['forecast_kst_dtm'] < '2024-01-01 00:00:00'
        val_mask = df_feats['forecast_kst_dtm'] >= '2024-01-01 00:00:00'
        
        X_train = df_feats.loc[train_mask, feature_cols].reset_index(drop=True)
        y_train = df_feats.loc[train_mask, target_col].reset_index(drop=True)
        X_val = df_feats.loc[val_mask, feature_cols].reset_index(drop=True)
        y_val = df_feats.loc[val_mask, target_col].reset_index(drop=True)
        
        # 스케일러 정의 및 스케일링
        scaler = MaxAbsScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # --- Optuna 목적 함수 정의 (대회 Score 극대화) ---
        def objective(trial):
            # 하이퍼파라미터 정의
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
            
            # 예측값 클리핑 및 평가지표 계산
            preds = np.clip(model.predict(X_val_scaled), 0, CAPACITY_KWH[g])
            score, _, _ = calculate_group_metric(y_val, preds, CAPACITY_KWH[g])
            return score
            
        print("  * Running Optuna hyperparameter optimization (30 trials)...")
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=30)
        
        best_params = study.best_trial.params
        print(f"    - Best Trial Score: {study.best_value:.5f}")
        print(f"    - Best Params     : {best_params}")
        best_params_dict[g] = best_params
        
        # 최적 파라미터 적용하여 Holdout 검증셋 성능 산출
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
        
        val_preds = np.clip(val_model.predict(X_val_scaled), 0, CAPACITY_KWH[g])
        score, one_minus_nmae, ficr = calculate_group_metric(y_val, val_preds, CAPACITY_KWH[g])
        
        print(f"  * [Holdout Validation Score for Group {g}]")
        print(f"    - 1-NMAE    : {one_minus_nmae:.5f}")
        print(f"    - FICR      : {ficr:.5f}")
        print(f"    - Total Score: {score:.5f}")
        
        group_results[g] = {
            'score': score,
            'one_minus_nmae': one_minus_nmae,
            'ficr': ficr
        }
        
        # --- 전체 데이터(2022~2024)에 대해 최종 모델 재학습 (Retrain) ---
        print("  * Retraining final model on full 2022-2024 data...")
        X_full = df_feats[feature_cols].reset_index(drop=True)
        y_full = df_feats[target_col].reset_index(drop=True)
        
        scaler_full = MaxAbsScaler()
        X_full_scaled = scaler_full.fit_transform(X_full)
        
        # 최종 학습은 early stopping이 없으므로 최적 iteration 적용
        best_iteration = val_model.best_iteration if val_model.best_iteration > 0 else 1000
        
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
        
        # 모델 및 스케일러 저장
        with open(f"past/xgb_group{g}.pkl", 'wb') as f:
            pickle.dump(final_model, f)
        with open(f"past/scaler_group{g}.pkl", 'wb') as f:
            pickle.dump(scaler_full, f)
        print(f"  * Saved model & scaler to past/ folder.")
        
    # 하이퍼파라미터 백업 파일 저장
    with open('past/xgb_best_params.json', 'w') as f:
        json.dump(best_params_dict, f, indent=4)
        
    # 전체 그룹 평균 점수 계산 및 출력
    if group_results:
        mean_score = np.mean([r['score'] for r in group_results.values()])
        mean_nmae = np.mean([r['one_minus_nmae'] for r in group_results.values()])
        mean_ficr = np.mean([r['ficr'] for r in group_results.values()])
        
        print("\n==================== Validation Summary ====================")
        print(f"  * Mean 1-NMAE   : {mean_nmae:.5f}")
        print(f"  * Mean FICR     : {mean_ficr:.5f}")
        print(f"  * Mean Score    : {mean_score:.5f}")
        print("=============================================================")

if __name__ == '__main__':
    main()
