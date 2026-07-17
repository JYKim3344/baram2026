import os
import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
import lightgbm as lgb

# 모듈 임포트
from preprocess import preprocess_forecast_data, CAPACITIES
from model import TSWindowDataset, TSFeatureTransformer

# 경로 정의
DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TEST_DIR = os.path.join(DATA_DIR, "test")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/saved_models_fusion"
BASE_OUT_DIR = "/home/applemango/workspace/baram2026/data_anal"

# 융합 모델에 특화되어 그리드 서치로 신규 발굴된 최적 보정 파라미터 (이상치 미정제 모델 전용)
SCALING_PARAMS = {
    'kpx_group_1': {'a': 1.05, 'b': 250.0},
    'kpx_group_2': {'a': 1.03, 'b': 230.0},
    'kpx_group_3': {'a': 1.00, 'b': 250.0}
}

def main():
    print("Loading test forecasts and submission template...")
    df_sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    df_sub['forecast_kst_dtm'] = pd.to_datetime(df_sub['forecast_kst_dtm'])
    
    # 테스트 및 마지막 훈련 데이터 Concat 윈도우 구축
    df_test_ldaps = pd.read_csv(os.path.join(TEST_DIR, "ldaps_test.csv"))
    df_test_ldaps['kst_dtm'] = pd.to_datetime(df_test_ldaps['forecast_kst_dtm'])
    df_test_hourly = df_test_ldaps.groupby('kst_dtm').mean(numeric_only=True).reset_index()
    
    df_train_ldaps = pd.read_csv(os.path.join(TRAIN_DIR, "ldaps_train.csv"))
    df_train_ldaps['kst_dtm'] = pd.to_datetime(df_train_ldaps['forecast_kst_dtm'])
    df_train_hourly = df_train_ldaps.groupby('kst_dtm').mean(numeric_only=True).reset_index()
    df_train_last5 = df_train_hourly.sort_values('kst_dtm').tail(5).copy()
    
    df_merged = pd.concat([df_train_last5, df_test_hourly], ignore_index=True)
    df_merged = df_merged.sort_values('kst_dtm').reset_index(drop=True)
    
    # 융합 전처리 모듈 기용
    df_preprocessed = preprocess_forecast_data(df_merged)
    
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seq_len = 6
    
    # 3개 그룹 추론 연동 루프
    for target_col in ['kpx_group_1', 'kpx_group_2', 'kpx_group_3']:
        print(f"\n[FUSION PREDICT] Predicting for {target_col}...")
        capacity = CAPACITIES[target_col]
        
        # 스케일러 복원
        scaler_path = os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}.joblib")
        scaler = joblib.load(scaler_path)
        
        X_raw = df_preprocessed[feature_cols].values
        X_scaled = scaler.transform(X_raw)
        
        # 윈도우 분할
        dataset = TSWindowDataset(X_scaled, y_arr=None, seq_len=seq_len)
        
        # PyTorch Transformer 로드 및 임베딩 추출
        transformer = TSFeatureTransformer(input_dim=len(feature_cols), seq_len=seq_len).to(device)
        torch_path = os.path.join(MODEL_SAVE_DIR, f"transformer_{target_col}.pt")
        transformer.load_state_dict(torch.load(torch_path, map_location=device))
        transformer.eval()
        
        embeddings = []
        with torch.no_grad():
            for i in range(len(dataset)):
                X_seq = dataset[i].unsqueeze(0).to(device)
                embed = transformer(X_seq)
                embeddings.append(embed.cpu().numpy())
        X_embed = np.vstack(embeddings)
        
        # 최종 Concat 피처 데이터셋 생성
        X_final = np.hstack([X_scaled[seq_len-1:], X_embed])
        
        # 5-1. LightGBM 추론
        lgb_path = os.path.join(MODEL_SAVE_DIR, f"lgb_{target_col}.txt")
        lgb_model = lgb.Booster(model_file=lgb_path)
        lgb_preds_ratio = lgb_model.predict(X_final)
        
        # 5-2. XGBoost 추론
        xgb_path = os.path.join(MODEL_SAVE_DIR, f"xgb_{target_col}.json")
        bst = xgb.Booster()
        bst.load_model(xgb_path)
        dtest = xgb.DMatrix(X_final)
        xgb_preds_ratio = bst.predict(dtest)
        
        # 5-3. 2-way Soft 앙상블 평균 결합 (0.5 : 0.5)
        ensemble_preds_ratio = 0.5 * lgb_preds_ratio + 0.5 * xgb_preds_ratio
        
        # 5-4. 용량 복원 및 정산금 타깃 사후 보정 Scaling 적용 (a * y + b)
        preds_kwh_base = ensemble_preds_ratio * capacity
        
        a = SCALING_PARAMS[target_col]['a']
        b = SCALING_PARAMS[target_col]['b']
        preds_kwh_scaled = a * preds_kwh_base + b
        
        # 최종 출력 0.0 ~ Capacity 범위로 타이트하게 클리핑
        preds_kwh_final = np.clip(preds_kwh_scaled, 0.0, capacity)
        
        # 제출용 데이터프레임 매칭
        df_target_time = df_preprocessed['kst_dtm'].iloc[seq_len-1:].reset_index(drop=True)
        df_preds = pd.DataFrame({
            'forecast_kst_dtm': df_target_time,
            'preds': preds_kwh_final
        })
        
        # sample_submission의 정렬에 맞춰 Merge 조인 기입
        df_sub = pd.merge(df_sub.drop(columns=[target_col]), df_preds, on='forecast_kst_dtm', how='left')
        df_sub = df_sub.rename(columns={'preds': target_col})
        df_sub[target_col] = df_sub[target_col].fillna(0.0)
        
    # 6. 최종 예측 제출본 저장
    out_path = os.path.join(BASE_OUT_DIR, "submission_fusion.csv")
    df_sub.to_csv(out_path, index=False)
    print(f"\n[Fusion Predict Success] Final Submission saved successfully to: {out_path}")
    print(df_sub.head(10))

if __name__ == "__main__":
    main()
