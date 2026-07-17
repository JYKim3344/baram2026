import os
import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

# 모듈 임포트
from preprocess import preprocess_forecast_data, CAPACITIES
from model import TSWindowDataset, TSFeatureTransformer

# 경로 정의
DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TEST_DIR = os.path.join(DATA_DIR, "test")
TRAIN_DIR = os.path.join(DATA_DIR, "train")
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/saved_models"
BASE_OUT_DIR = "/home/applemango/workspace/baram2026/data_anal"

def main():
    print("Loading test forecasts and templates...")
    # 1. 제출 템플릿 로드
    df_sub = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    df_sub['forecast_kst_dtm'] = pd.to_datetime(df_sub['forecast_kst_dtm'])
    
    # 2. 테스트 예보 로드 및 시간별 평균 가공
    df_test_ldaps = pd.read_csv(os.path.join(TEST_DIR, "ldaps_test.csv"))
    df_test_ldaps['kst_dtm'] = pd.to_datetime(df_test_ldaps['forecast_kst_dtm'])
    df_test_hourly = df_test_ldaps.groupby('kst_dtm').mean(numeric_only=True).reset_index()
    
    # 3. 테스트 첫 5시간의 윈도우 누락을 막기 위해 훈련 예보의 마지막 5시간 로드
    df_train_ldaps = pd.read_csv(os.path.join(TRAIN_DIR, "ldaps_train.csv"))
    df_train_ldaps['kst_dtm'] = pd.to_datetime(df_train_ldaps['forecast_kst_dtm'])
    df_train_hourly = df_train_ldaps.groupby('kst_dtm').mean(numeric_only=True).reset_index()
    df_train_last5 = df_train_hourly.sort_values('kst_dtm').tail(5).copy()
    
    # 4. 수직 병합 (Concat) 및 전처리 수행
    df_merged = pd.concat([df_train_last5, df_test_hourly], ignore_index=True)
    df_merged = df_merged.sort_values('kst_dtm').reset_index(drop=True)
    
    # 기상 예보 전처리 함수 기용
    df_preprocessed = preprocess_forecast_data(df_merged)
    
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'temp_c', 
        'is_winter_cold', 'icing_risk_index'
    ]
    
    # 디바이스 정의
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 5. 각 그룹별 추론 및 매핑 루프
    for target_col in ['kpx_group_1', 'kpx_group_2', 'kpx_group_3']:
        print(f"\n[PREDICT CORE] Predicting for {target_col}...")
        capacity = CAPACITIES[target_col]
        
        # 스케일러 복원
        scaler_path = os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}.joblib")
        scaler = joblib.load(scaler_path)
        
        X_raw = df_preprocessed[feature_cols].values
        X_scaled = scaler.transform(X_raw)
        
        # 윈도우 데이터셋 생성 (y_arr = None)
        seq_len = 6
        dataset = TSWindowDataset(X_scaled, y_arr=None, seq_len=seq_len)
        
        # PyTorch Transformer 로드 및 임베딩 추출
        transformer = TSFeatureTransformer(input_dim=len(feature_cols), seq_len=seq_len).to(device)
        torch_path = os.path.join(MODEL_SAVE_DIR, f"transformer_{target_col}.pt")
        transformer.load_state_dict(torch.load(torch_path, map_location=device))
        transformer.eval()
        
        embeddings = []
        with torch.no_grad():
            for i in range(len(dataset)):
                X_seq = dataset[i].unsqueeze(0).to(device) # Batch dimension
                embed = transformer(X_seq)
                embeddings.append(embed.cpu().numpy())
        X_embed = np.vstack(embeddings)
        
        # 윈도우 매칭 Concat (앞선 5시간 훈련 데이터를 덧붙였기 때문에, 인덱스가 test의 첫 시점과 완벽하게 매칭됨)
        X_final = np.hstack([X_scaled[seq_len-1:], X_embed])
        
        # XGBoost 로드 및 최종 비율 예측
        bst = xgb.Booster()
        xgb_path = os.path.join(MODEL_SAVE_DIR, f"xgb_{target_col}.json")
        bst.load_model(xgb_path)
        
        dtest = xgb.DMatrix(X_final)
        preds_ratio = bst.predict(dtest)
        
        # 0 ~ 1.0 비율을 발전량(kWh)으로 복원 및 클리핑
        preds_kwh = (preds_ratio * capacity).clip(0.0, capacity)
        
        # 시간 정렬 확인 및 예측값 맵핑
        df_target_time = df_preprocessed['kst_dtm'].iloc[seq_len-1:].reset_index(drop=True)
        df_preds = pd.DataFrame({
            'forecast_kst_dtm': df_target_time,
            'preds': preds_kwh
        })
        
        # sample_submission의 정렬에 맞춰 Merge 조인 기입
        df_sub = pd.merge(df_sub.drop(columns=[target_col]), df_preds, on='forecast_kst_dtm', how='left')
        df_sub = df_sub.rename(columns={'preds': target_col})
        # 혹시 누락된 구간이 있다면 안전하게 0.0 대치
        df_sub[target_col] = df_sub[target_col].fillna(0.0)
        
    # 6. 최종 예측 제출본 저장
    out_path = os.path.join(BASE_OUT_DIR, "submission_hybrid.csv")
    df_sub.to_csv(out_path, index=False)
    print(f"\n[Predict Success] Submission file saved successfully to: {out_path}")
    print(df_sub.head(10))

if __name__ == "__main__":
    main()
