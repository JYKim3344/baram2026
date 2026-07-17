import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
import xgboost as xgb
import optuna
from sklearn.preprocessing import StandardScaler

# 경고 메시지 필터링
import warnings
warnings.filterwarnings('ignore')

# 경로 수정 및 모듈 임포트
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from preprocess import load_train_dataset, preprocess_forecast_data, CAPACITIES
from utils import official_metric

TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
TEST_DIR = "/home/applemango/workspace/baram2026/open_origin/test"
ORIGIN_DIR = "/home/applemango/workspace/baram2026/open_origin"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/saved_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def train_and_evaluate(df_group, target_col, capacity, feature_cols, params):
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
    
    model = xgb.XGBRegressor(**params)
    model.fit(
        X_train_scaled, y_train,
        eval_set=[(X_val_scaled, y_val)],
        verbose=False
    )
    
    val_preds = np.clip(model.predict(X_val_scaled), 0.0, capacity)
    
    # 공식 스코어 계산
    score, one_minus_nmae, ficr, raw_nmae = official_metric(
        {target_col: y_val.values}, {target_col: val_preds}, {target_col: capacity}
    )
    
    return score, raw_nmae, model, scaler

def main():
    print("==================== Constrained TPE Optimization (No TCN) ====================")
    
    # 1. 훈련 데이터 로딩
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=False)
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'])
    
    # 예보 입력 피처들 정의
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    
    # 그룹별 NMAE 제약 조건 선치값 정의 (각각 이전 베스트 점수 부근 안전선)
    # nmae <= threshold 조건 만족 유도
    nmae_thresholds = {
        1: 0.1585,  # Group 1: 15.85% 이하
        2: 0.1630,  # Group 2: 16.30% 이하
        3: 0.1750   # Group 3: 17.50% 이하
    }
    
    opt_params_all = {}
    actual_dict = {}
    pred_dict = {}
    
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        capacity = CAPACITIES[target_col]
        print(f"\n>>> Tuning & Training for {target_col} (Constrained TPE)...")
        
        df_group = df.dropna(subset=[target_col]).reset_index(drop=True)
        threshold = nmae_thresholds[g]
        
        # 제약 조건 함수: nmae - threshold <= 0.0 만족 시 Feasible
        def constraints_func(trial):
            nmae = trial.user_attrs.get("nmae", 1.0)
            return (nmae - threshold,)
            
        def objective(trial):
            # 탐색할 하이퍼파라미터 정의
            params = {
                'objective': 'reg:absoluteerror',
                'eval_metric': 'mae',
                'random_state': 42,
                'device': 'cuda',
                'tree_method': 'hist',
                'n_estimators': 3000,
                'early_stopping_rounds': 200,
                
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
                'max_depth': trial.suggest_int('max_depth', 4, 8),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 30),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-3, 10.0, log=True)
            }
            
            score, nmae, _, _ = train_and_evaluate(df_group, target_col, capacity, feature_cols, params)
            
            # 제약 조건 판단용 user_attr 저장 (단수형 set_user_attr 사용)
            trial.set_user_attr("nmae", nmae)
            
            return score
            
        # 제약 조건부 TPE Sampler 생성
        sampler = optuna.samplers.TPESampler(constraints_func=constraints_func, seed=42)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(objective, n_trials=30, show_progress_bar=False)
        
        # 최적 파라미터 덤프
        best_trial = study.best_trial
        best_params = best_trial.params
        best_score = best_trial.value
        best_nmae = best_trial.user_attrs["nmae"]
        
        print(f"  * [Best Trial (Constrained)] Score: {best_score:.5f} | NMAE: {best_nmae*100:.4f}% | Params: {best_params}")
        
        # 최적 파라미터로 로컬 Holdout 예측치 추출
        final_params = {
            'objective': 'reg:absoluteerror',
            'eval_metric': 'mae',
            'random_state': 42,
            'device': 'cuda',
            'tree_method': 'hist',
            'n_estimators': 3000,
            'early_stopping_rounds': 200
        }
        final_params.update(best_params)
        
        _, _, best_model, best_scaler = train_and_evaluate(df_group, target_col, capacity, feature_cols, final_params)
        
        # 검증 셋 예측치 추출
        val_mask = df_group['kst_dtm'] >= '2024-01-01 00:00:00'
        X_val = df_group.loc[val_mask, feature_cols].reset_index(drop=True)
        y_val = df_group.loc[val_mask, target_col].reset_index(drop=True)
        X_val_scaled = best_scaler.transform(X_val)
        val_preds = np.clip(best_model.predict(X_val_scaled), 0.0, capacity)
        
        actual_dict[target_col] = y_val.values
        pred_dict[target_col] = val_preds
        opt_params_all[g] = best_params
        
        # -----------------------------------------------------------------
        # 전체 데이터셋 (2022-2024)에 대한 최종 재학습 수행
        # -----------------------------------------------------------------
        print(f"  * Retraining on full 2022-2024 dataset using best constrained params...")
        X_full = df_group[feature_cols].values
        y_full = df_group[target_col].values
        
        scaler_full = StandardScaler()
        X_full_scaled = scaler_full.fit_transform(X_full)
        
        # 전체 재학습 시에는 eval_set이 없으므로 early_stopping_rounds를 제외해야 에러가 나지 않습니다.
        final_params_full = final_params.copy()
        final_params_full.pop('early_stopping_rounds', None)
        
        model_full = xgb.XGBRegressor(**final_params_full)
        model_full.fit(X_full_scaled, y_full, verbose=False)
        
        # 저장
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_constrained.pkl"), 'wb') as f:
            pickle.dump(scaler_full, f)
        with open(os.path.join(MODEL_SAVE_DIR, f"xgb_model_{target_col}_constrained.pkl"), 'wb') as f:
            pickle.dump(model_full, f)
            
    # 최종 검증 점수 리포트
    print("\n==================== [OFFICIAL VALIDATION SUMMARY - Constrained TPE] ====================")
    total_score, one_minus_nmae, ficr, _ = official_metric(actual_dict, pred_dict, CAPACITIES)
    print("\n----------------------------------------------------------------------------")
    print(f"★ 제약 조건부 튜닝 최종 총점 (Score) : {total_score*100:.4f} 점")
    print(f"  1) 평균 예측오차율 (1 - NMAE)       : {one_minus_nmae*100:.4f}% (NMAE: {(1.0 - one_minus_nmae)*100:.4f}%)")
    print(f"  2) 정산금획득률 (FICR)              : {ficr*100:.4f}%")
    print("----------------------------------------------------------------------------")
    
    # -----------------------------------------------------------------
    # 최종 테스트 데이터 추론 및 제출물 생성
    # -----------------------------------------------------------------
    print("\n==================== Start Constrained Inference ====================")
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
        
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_constrained.pkl"), 'rb') as f:
            scaler_full = pickle.load(f)
        with open(os.path.join(MODEL_SAVE_DIR, f"xgb_model_{target_col}_constrained.pkl"), 'rb') as f:
            model_full = pickle.load(f)
            
        X_test = df_features[feature_cols].values
        X_test_scaled = scaler_full.transform(X_test)
        
        test_preds = np.clip(model_full.predict(X_test_scaled), 0.0, capacity)
        df_sub[target_col] = test_preds
        print(f"  * [Constrained Group {g}] Mean={test_preds.mean():.2f} kWh, Max={test_preds.max():.2f} kWh")
        
    out_path = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/submission_xgb_constrained_tpe.csv"
    df_sub.to_csv(out_path, index=False, encoding='utf-8')
    print(f"\n==================== Constrained Submission Saved to {out_path} ====================")

if __name__ == '__main__':
    main()
