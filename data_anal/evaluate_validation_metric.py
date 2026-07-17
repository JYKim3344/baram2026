import os
import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

# 모듈 임포트
from model_src.preprocess import load_train_dataset, CAPACITIES
from model_src.model import TSWindowDataset, TSFeatureTransformer

# 경로 정의
TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/saved_models"

# -------------------------------------------------------------
# [공식 대회 평가 산식 그대로 이식]
# -------------------------------------------------------------
def official_metric(actual_dict, pred_dict):
    group_nmae = []
    group_ficr = []
    
    TARGET_COLS = ["kpx_group_1", "kpx_group_2", "kpx_group_3"]
    
    for col in TARGET_COLS:
        actual = actual_dict[col]
        forecast = pred_dict[col]
        capacity = CAPACITIES[col]
        
        # 1. 실제 발전량이 설비용량의 10% 이상인 시간대만 평가
        valid = actual >= capacity * 0.10
        
        v_actual = actual[valid]
        v_forecast = forecast[valid]
        
        # 2. NMAE 계산
        error_rate = np.abs(v_forecast - v_actual) / capacity
        mean_error = np.mean(error_rate)
        group_nmae.append(mean_error)
        
        # 3. FICR 계산
        unit_price = np.select(
            [error_rate <= 0.06, error_rate <= 0.08],
            [4.0, 3.0],
            default=0.0,
        )
        
        earned_settlement = np.sum(v_actual * unit_price)
        max_settlement = np.sum(v_actual * 4.0)
        
        ficr_val = earned_settlement / max_settlement
        group_ficr.append(ficr_val)
        
        print(f"[{col}] 유효시간 수: {len(v_actual)} | NMAE: {mean_error*100:.4f}% | FICR: {ficr_val*100:.4f}%")
        
    one_minus_nmae = 1 - np.mean(group_nmae)
    ficr = np.mean(group_ficr)
    total_score = 0.5 * one_minus_nmae + 0.5 * ficr
    
    return total_score, one_minus_nmae, ficr

def main():
    print("Loading preprocessed dataset for verification...")
    # 훈련용 정제 데이터 로드 (이상치 드롭 상태)
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=True)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    seq_len = 6
    
    actual_dict = {}
    pred_dict = {}
    
    # 3개 그룹 각각에 대해 검증 세트 예측 수행
    for target_col in ['kpx_group_1', 'kpx_group_2', 'kpx_group_3']:
        df_sub = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
        capacity = CAPACITIES[target_col]
        
        feature_cols = [
            'wind_speed_calc', 'wd_sin', 'wd_cos', 'temp_c', 
            'is_winter_cold', 'icing_risk_index'
        ]
        
        X_raw = df_sub[feature_cols].values
        y_raw = (df_sub[target_col].values / capacity).clip(0.0, 1.0)
        
        # 스케일러 복원
        scaler_path = os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}.joblib")
        scaler = joblib.load(scaler_path)
        X_scaled = scaler.transform(X_raw)
        
        # 훈련/검증 분할선 (동일하게 마지막 20% 홀드아웃)
        split_idx = int(len(df_sub) * 0.8)
        
        # 검증 세트 슬라이딩 데이터셋 생성
        X_val_scaled = X_scaled[split_idx:]
        y_val_ratio = y_raw[split_idx:]
        
        dataset = TSWindowDataset(X_val_scaled, y_arr=None, seq_len=seq_len)
        
        # Transformer 로드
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
        
        # Concat 및 정렬
        X_final = np.hstack([X_val_scaled[seq_len-1:], X_embed])
        y_final_kwh = y_val_ratio[seq_len-1:] * capacity
        
        # XGBoost 로드 및 최종 예측
        bst = xgb.Booster()
        xgb_path = os.path.join(MODEL_SAVE_DIR, f"xgb_{target_col}.json")
        bst.load_model(xgb_path)
        
        dval = xgb.DMatrix(X_final)
        preds_ratio = bst.predict(dval)
        preds_kwh = (preds_ratio * capacity).clip(0.0, capacity)
        
        # 실제값 및 예측값 수집
        actual_dict[target_col] = y_final_kwh
        pred_dict[target_col] = preds_kwh
        
    # 최종 공식 스코어 계산
    print("\n==================== [OFFICIAL VALIDATION METRIC SCORE] ====================")
    total_score, one_minus_nmae, ficr = official_metric(actual_dict, pred_dict)
    
    print("\n----------------------------------------------------------------------------")
    print(f"★ 최종 평가 산식 총점 (Score)        : {total_score*100:.4f} 점")
    print(f"  1) 평균 예측오차율 (1 - NMAE)       : {one_minus_nmae*100:.4f}%")
    print(f"  2) 정산금획득률 (FICR)              : {ficr*100:.4f}%")
    print("----------------------------------------------------------------------------")

if __name__ == "__main__":
    main()
