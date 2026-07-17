import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler

# 모듈 임포트
from preprocess import load_train_dataset, CAPACITIES
from model import TSWindowDataset, TSFeatureTransformer

TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/saved_models_fusion"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def run_group_training(df, target_col, seq_len=6):
    print(f"\n==================== [FUSION TRAIN] {target_col} ====================")
    
    # 1. 타깃 결측치 제거
    df_train = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
    capacity = CAPACITIES[target_col]
    
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    
    X_raw = df_train[feature_cols].values
    y_raw = (df_train[target_col].values / capacity).clip(0.0, 1.0)
    
    # 2. 피처 StandardScaler 스케일링
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    # 스케일러 저장
    scaler_path = os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}.joblib")
    joblib.dump(scaler, scaler_path)
    
    # 3. DataLoader 준비
    dataset = TSWindowDataset(X_scaled, y_raw, seq_len=seq_len)
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    
    # 4. PyTorch Transformer 학습
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    transformer = TSFeatureTransformer(input_dim=len(feature_cols), seq_len=seq_len).to(device)
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(transformer.parameters(), lr=0.001)
    
    transformer.train()
    for epoch in range(5):
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = transformer(X_batch)
            loss = criterion(outputs.mean(dim=1), y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Transformer Epoch {epoch+1}/5 - Loss: {epoch_loss/len(loader):.6f}")
        
    # Transformer 모델 가중치 저장
    torch_path = os.path.join(MODEL_SAVE_DIR, f"transformer_{target_col}.pt")
    torch.save(transformer.state_dict(), torch_path)
    
    # 5. Transformer 임베딩 추출
    transformer.eval()
    embeddings = []
    with torch.no_grad():
        for X_batch, _ in loader:
            X_batch = X_batch.to(device)
            embed = transformer(X_batch)
            embeddings.append(embed.cpu().numpy())
    X_embed = np.vstack(embeddings)
    
    # 윈도우 정렬 조인
    X_final = np.hstack([X_scaled[seq_len-1:], X_embed])
    y_final = y_raw[seq_len-1:]
    
    # 6. 샘플 가중치 적용 (발전량 비율 >= 50% 일 때 1.25배)
    weights = np.where(y_final >= 0.5, 1.25, 1.0)
    
    # 7-1. LightGBM 훈련 (L1 / MAE Objective)
    print("Training LightGBM Regressor (MAE Loss)...")
    lgb_train_data = lgb.Dataset(X_final, label=y_final, weight=weights)
    lgb_params = {
        'objective': 'regression_l1', # MAE 최적화
        'metric': 'mae',
        'learning_rate': 0.05,
        'num_leaves': 64,
        'min_data_in_leaf': 200,
        'bagging_fraction': 0.8,
        'feature_fraction': 0.8,
        'verbosity': -1,
        'seed': 42
    }
    lgb_model = lgb.train(lgb_params, lgb_train_data, num_boost_round=150)
    
    lgb_path = os.path.join(MODEL_SAVE_DIR, f"lgb_{target_col}.txt")
    lgb_model.save_model(lgb_path)
    print(f"LightGBM saved to: {lgb_path}")
    
    # 7-2. XGBoost 훈련 (L1 / MAE Objective)
    print("Training XGBoost Regressor (MAE Loss)...")
    dtrain = xgb.DMatrix(X_final, label=y_final, weight=weights)
    xgb_params = {
        'objective': 'reg:absoluteerror', # 17번 로그 MAE 최적화
        'eval_metric': 'mae',
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'seed': 42
    }
    bst = xgb.train(xgb_params, dtrain, num_boost_round=150)
    
    xgb_path = os.path.join(MODEL_SAVE_DIR, f"xgb_{target_col}.json")
    bst.save_model(xgb_path)
    print(f"XGBoost saved to: {xgb_path}")

def main():
    # 훈련 데이터 전처리 및 이상치 정제 적용 로드 -> drop_anomalies=False 로 변경
    df_train = load_train_dataset(TRAIN_DIR, drop_anomalies=False)
    
    # 3개 그룹 순차 훈련 진행
    for col in ['kpx_group_1', 'kpx_group_2', 'kpx_group_3']:
        run_group_training(df_train, col, seq_len=6)
        
    print("\n[Fusion Train Success] All LGBM, XGBoost, and Transformer models saved successfully!")

if __name__ == "__main__":
    main()
