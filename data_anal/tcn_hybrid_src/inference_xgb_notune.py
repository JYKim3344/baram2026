import os
import sys
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb

# 경로 설정 및 전처리 모듈 임포트
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from preprocess import preprocess_forecast_data, CAPACITIES

TEST_DIR = "/home/applemango/workspace/baram2026/open_origin/test"
ORIGIN_DIR = "/home/applemango/workspace/baram2026/open_origin"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/saved_models"

def main():
    print("==================== Phase 1 Inference: Generating Submission ====================")
    
    # 1. 제출 양식 로드
    sub_path = os.path.join(ORIGIN_DIR, "sample_submission.csv")
    if not os.path.exists(sub_path):
        print(f"Error: {sub_path} not found.")
        return
    df_sub = pd.read_csv(sub_path)
    df_sub['forecast_kst_dtm'] = pd.to_datetime(df_sub['forecast_kst_dtm'])
    
    # 2. 테스트 기상 예보 데이터 로딩 및 전처리
    print("[Inference] Loading and preprocessing LDAPS test data...")
    df_ldaps_test = pd.read_csv(os.path.join(TEST_DIR, "ldaps_test.csv"))
    df_ldaps_test['forecast_kst_dtm'] = pd.to_datetime(df_ldaps_test['forecast_kst_dtm'])
    
    # 1시간 단위 평균 Resampling
    df_ldaps_hourly = df_ldaps_test.groupby('forecast_kst_dtm').mean(numeric_only=True).reset_index()
    
    # forecast_kst_dtm을 kst_dtm으로 변경하여 preprocess 함수가 정상 작동하게 한 뒤 복원
    df_ldaps_hourly = df_ldaps_hourly.rename(columns={'forecast_kst_dtm': 'kst_dtm'})
    df_ldaps_clean = preprocess_forecast_data(df_ldaps_hourly)
    df_ldaps_clean = df_ldaps_clean.rename(columns={'kst_dtm': 'forecast_kst_dtm'})
    
    # 제출 양식의 시간 축 기준으로 조인 (정렬 보장)
    df_features = pd.merge(df_sub[['forecast_kst_dtm']], df_ldaps_clean, on='forecast_kst_dtm', how='left')
    
    # 조인 시 결측이 생긴 경우 보간
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    df_features[feature_cols] = df_features[feature_cols].interpolate(method='linear').bfill().ffill()
    
    # 3. 그룹별 추론 수행
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        print(f"\n>>> Running Inference for {target_col}...")
        
        # 모델 및 스케일러 복원
        scaler_path = os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}_notune.pkl")
        model_path = os.path.join(MODEL_SAVE_DIR, f"xgb_notune_group{g}.pkl")
        
        if not (os.path.exists(scaler_path) and os.path.exists(model_path)):
            print(f"Error: Scaler or Model not found for Group {g}. Please run training first.")
            continue
            
        with open(scaler_path, 'rb') as f:
            scaler = pickle.load(f)
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
            
        # 피처 추출 및 스케일링
        X_test = df_features[feature_cols].values
        X_test_scaled = scaler.transform(X_test)
        
        # 예측 및 클리핑
        preds = model.predict(X_test_scaled)
        capacity = CAPACITIES[target_col]
        preds_clipped = np.clip(preds, 0.0, capacity)
        
        # 제출 DataFrame에 대입
        df_sub[target_col] = preds_clipped
        print(f"  * Generated predictions: Mean={preds_clipped.mean():.2f} kWh, Max={preds_clipped.max():.2f} kWh")
        
    # 4. 제출 파일 저장
    out_path = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/submission_xgb_notune.csv"
    df_sub.to_csv(out_path, index=False, encoding='utf-8')
    print(f"\n==================== Submission Saved to {out_path} ====================")

if __name__ == '__main__':
    main()
