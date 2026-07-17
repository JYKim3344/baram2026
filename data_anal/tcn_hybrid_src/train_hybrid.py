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
from preprocess import load_train_dataset, preprocess_forecast_data, CAPACITIES
from utils import official_metric

TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
TEST_DIR = "/home/applemango/workspace/baram2026/open_origin/test"
ORIGIN_DIR = "/home/applemango/workspace/baram2026/open_origin"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/saved_models"

def main():
    print("==================== Phase 3: Hybrid TCN Embedding + XGBoost Stacking ====================")
    
    # 1. 기존 학습 데이터 로드
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=False)
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'])
    
    # 기존 최적 튜닝 파라미터 로드
    params_path = "/home/applemango/workspace/baram2026/past/xgb_best_params.json"
    with open(params_path, 'r') as f:
        best_params_all = json.load(f)
        
    # 기상 예보 입력 피처들 정의
    forecast_features = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    
    actual_dict = {}
    pred_dict = {}
    validation_summary = {}
    
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        capacity = CAPACITIES[target_col]
        print(f"\n>>> Hybrid Stacking for {target_col}...")
        
        # 2. TCN 맥락 임베딩 CSV 파일 로드 및 조인
        train_embed_path = os.path.join(MODEL_SAVE_DIR, f"tcn_embed_train_group{g}.csv")
        df_embed = pd.read_csv(train_embed_path)
        df_embed['kst_dtm'] = pd.to_datetime(df_embed['kst_dtm'])
        
        df_group = pd.merge(df, df_embed, on='kst_dtm', how='inner')
        df_group = df_group.dropna(subset=[target_col]).reset_index(drop=True)
        
        # 피처 컬럼 구성: 기상 예보 + TCN 64차원 임베딩
        embed_cols = [f"tcn_embed_g{g}_{i:02d}" for i in range(64)]
        feature_cols = forecast_features + embed_cols
        
        print(f"    - Stacked Features Count: {len(feature_cols)} (Forecast: {len(forecast_features)}, TCN Embeds: {len(embed_cols)})")
        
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
        
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_hybrid.pkl"), 'wb') as f:
            pickle.dump(scaler, f)
            
        # 기존 최적 파라미터 로딩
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
        
        # 검증 셋 예측 및 클리핑
        val_preds = np.clip(model.predict(X_val_scaled), 0.0, capacity)
        
        actual_dict[target_col] = y_val.values
        pred_dict[target_col] = val_preds
        
        # 지표 산출
        score, one_minus_nmae, ficr, raw_nmae = official_metric(
            {target_col: y_val.values}, {target_col: val_preds}, {target_col: capacity}
        )
        
        print(f"  * [Hybrid Group {g}] Score: {score:.5f} | NMAE: {raw_nmae*100:.4f}% | FICR: {ficr*100:.4f}%")
        
        # -----------------------------------------------------------------
        # 전체 데이터셋 (2022-2024)에 대한 최종 재학습 수행
        # -----------------------------------------------------------------
        print(f"    - Retraining final model on full 2022-2024 dataset...")
        X_full = df_group[feature_cols].values
        y_full = df_group[target_col].values
        
        scaler_full = StandardScaler()
        X_full_scaled = scaler_full.fit_transform(X_full)
        
        # 전체 재학습 시에는 early_stopping_rounds를 제외
        opt_params_full = opt_params.copy()
        opt_params_full.pop('early_stopping_rounds', None)
        
        model_full = xgb.XGBRegressor(**opt_params_full)
        model_full.fit(X_full_scaled, y_full, verbose=False)
        
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_hybrid_full.pkl"), 'wb') as f:
            pickle.dump(scaler_full, f)
        with open(os.path.join(MODEL_SAVE_DIR, f"xgb_model_{target_col}_hybrid.pkl"), 'wb') as f:
            pickle.dump(model_full, f)
            
    # 전체 공식 점수 계산 및 출력
    print("\n==================== [OFFICIAL VALIDATION SUMMARY - Hybrid TCN Stacked] ====================")
    total_score, one_minus_nmae, ficr, _ = official_metric(actual_dict, pred_dict, CAPACITIES)
    print("\n----------------------------------------------------------------------------")
    print(f"★ 최종 하이브리드 결합 총점 (Score)  : {total_score*100:.4f} 점")
    print(f"  1) 평균 예측오차율 (1 - NMAE)       : {one_minus_nmae*100:.4f}% (NMAE: {(1.0 - one_minus_nmae)*100:.4f}%)")
    print(f"  2) 정산금획득률 (FICR)              : {ficr*100:.4f}%")
    print("----------------------------------------------------------------------------")
    
    # -----------------------------------------------------------------
    # 최종 테스트 데이터 추론 및 제출물 생성
    # -----------------------------------------------------------------
    print("\n==================== Start Final Test Inference with TCN Embeddings ====================")
    sub_path = os.path.join(ORIGIN_DIR, "sample_submission.csv")
    df_sub = pd.read_csv(sub_path)
    df_sub['forecast_kst_dtm'] = pd.to_datetime(df_sub['forecast_kst_dtm'])
    
    df_ldaps_test = pd.read_csv(os.path.join(TEST_DIR, "ldaps_test.csv"))
    df_ldaps_test['forecast_kst_dtm'] = pd.to_datetime(df_ldaps_test['forecast_kst_dtm'])
    df_ldaps_hourly = df_ldaps_test.groupby('forecast_kst_dtm').mean(numeric_only=True).reset_index()
    df_ldaps_hourly = df_ldaps_hourly.rename(columns={'forecast_kst_dtm': 'kst_dtm'})
    df_ldaps_clean = preprocess_forecast_data(df_ldaps_hourly)
    df_ldaps_clean = df_ldaps_clean.rename(columns={'kst_dtm': 'forecast_kst_dtm'})
    
    df_features_base = pd.merge(df_sub[['forecast_kst_dtm']], df_ldaps_clean, on='forecast_kst_dtm', how='left')
    df_features_base[forecast_features] = df_features_base[forecast_features].interpolate(method='linear').bfill().ffill()
    
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        capacity = CAPACITIES[target_col]
        
        # TCN 테스트 맥락 임베딩 파일 조인
        test_embed_path = os.path.join(MODEL_SAVE_DIR, f"tcn_embed_test_group{g}.csv")
        df_embed_test = pd.read_csv(test_embed_path)
        df_embed_test['forecast_kst_dtm'] = pd.to_datetime(df_embed_test['forecast_kst_dtm'])
        
        df_features_group = pd.merge(df_features_base, df_embed_test, on='forecast_kst_dtm', how='inner')
        
        embed_cols = [f"tcn_embed_g{g}_{i:02d}" for i in range(64)]
        feature_cols = forecast_features + embed_cols
        
        with open(os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_hybrid_full.pkl"), 'rb') as f:
            scaler_full = pickle.load(f)
        with open(os.path.join(MODEL_SAVE_DIR, f"xgb_model_{target_col}_hybrid.pkl"), 'rb') as f:
            model_full = pickle.load(f)
            
        X_test = df_features_group[feature_cols].values
        X_test_scaled = scaler_full.transform(X_test)
        
        test_preds = np.clip(model_full.predict(X_test_scaled), 0.0, capacity)
        df_sub[target_col] = test_preds
        print(f"  * [Hybrid Group {g}] Mean={test_preds.mean():.2f} kWh, Max={test_preds.max():.2f} kWh")
        
    out_path = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/submission_xgb_tpe_tcn.csv"
    df_sub.to_csv(out_path, index=False, encoding='utf-8')
    print(f"\n==================== Hybrid Submission Saved to {out_path} ====================")
    
    # 루트의 submission.csv에 최종 덮어쓰기 복사
    os.system(f"cp {out_path} /home/applemango/workspace/baram2026/submission.csv")
    print("==================== submission.csv in Workspace Root Adopted and Updated! ====================")

if __name__ == '__main__':
    main()
