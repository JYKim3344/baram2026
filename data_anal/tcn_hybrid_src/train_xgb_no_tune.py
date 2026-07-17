import os
import sys
import pickle
import json
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

# 경로 수정 및 모듈 임포트
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from preprocess import load_train_dataset, CAPACITIES
from utils import official_metric

TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/saved_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def main():
    print("==================== Phase 1 Baseline: XGBoost Training (No Tuning) ====================")
    
    # 1. 훈련 데이터 로드 (장기 셧다운 보존: drop_anomalies=False)
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=False)
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'])
    
    # 기존 최적 파라미터 로드
    params_path = "/home/applemango/workspace/baram2026/past/xgb_best_params.json"
    with open(params_path, 'r') as f:
        best_params_all = json.load(f)
    
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    
    actual_dict = {}
    pred_dict = {}
    validation_summary = {}
    
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        print(f"\n>>> Training for {target_col}...")
        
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
        
        # 스케일러 저장
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_notune.pkl"), 'wb') as f:
            pickle.dump(scaler, f)
            
        # 기존 최적 파라미터 추출
        best_params = best_params_all[str(g)]
        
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
        
        # 모델 학습
        model = xgb.XGBRegressor(**opt_params)
        model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_val_scaled, y_val)],
            verbose=False
        )
        
        # 검증 세트 예측
        val_preds = np.clip(model.predict(X_val_scaled), 0.0, capacity)
        
        actual_dict[target_col] = y_val.values
        pred_dict[target_col] = val_preds
        
        # 지표 산출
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
        
        # 모델 저장
        with open(os.path.join(MODEL_SAVE_DIR, f"xgb_notune_group{g}.pkl"), 'wb') as f:
            pickle.dump(model, f)
            
    # 전체 공식 스코어 계산
    print("\n==================== [OFFICIAL VALIDATION METRIC SCORE - Phase 1 Baseline] ====================")
    total_score, one_minus_nmae, ficr, _ = official_metric(actual_dict, pred_dict, CAPACITIES)
    
    mean_mae = np.mean([r['mae'] for r in validation_summary.values()])
    mean_rmse = np.mean([r['rmse'] for r in validation_summary.values()])
    mean_mape = np.mean([r['mape'] for r in validation_summary.values()])
    
    print("\n----------------------------------------------------------------------------")
    print(f"★ 최종 평가 산식 총점 (Score)        : {total_score*100:.4f} 점")
    print(f"  1) 평균 예측오차율 (1 - NMAE)       : {one_minus_nmae*100:.4f}% (NMAE: {(1.0 - one_minus_nmae)*100:.4f}%)")
    print(f"  2) 정산금획득률 (FICR)              : {ficr*100:.4f}%")
    print("----------------------------------------------------------------------------")
    print(f"  * 평균 MAE                          : {mean_mae:.2f} kWh")
    print(f"  * 평균 RMSE                         : {mean_rmse:.2f} kWh")
    print(f"  * 평균 MAPE                         : {mean_mape:.2f}%")
    print("============================================================================")

if __name__ == '__main__':
    main()
