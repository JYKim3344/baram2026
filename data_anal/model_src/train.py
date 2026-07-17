import os
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

# 모듈 임포트
from preprocess import load_train_dataset, CAPACITIES
from model import TSWindowDataset, TSFeatureTransformer

TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/saved_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

def run_group_training(df, target_col, seq_len=6):
    print(f"\n==================== [TRAIN CORE] {target_col} ====================")
    
    # 1. 타깃 컬럼 결측치 완벽 제외 (특히 Group 3 2022년 대응)
    df_train = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
    capacity = CAPACITIES[target_col]
    
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'temp_c', 
        'is_winter_cold', 'icing_risk_index'
    ]
    
    X_raw = df_train[feature_cols].values
    y_raw = (df_train[target_col].values / capacity).clip(0.0, 1.0)
    
    # 2. 피처 StandardScaler 스케일링
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    # 스케일러 저장
    scaler_path = os.path.join(MODEL_SAVE_DIR, f"scaler_{target_col}.joblib")
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to: {scaler_path}")
    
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
    print(f"Transformer weights saved to: {torch_path}")
    
    # 5. Transformer 시계열 맥락 임베딩 추출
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
    
    # 7. XGBoost 학습
    dtrain = xgb.DMatrix(X_final, label=y_final, weight=weights)
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'seed': 42
    }
    
    bst = xgb.train(params, dtrain, num_boost_round=120)
    
    # XGBoost 모델 저장
    xgb_path = os.path.join(MODEL_SAVE_DIR, f"xgb_{target_col}.json")
    bst.save_model(xgb_path)
    print(f"XGBoost model saved to: {xgb_path}")

def main():
    # 1. 훈련 데이터셋 결측 보간 및 이상치 드롭 수행하여 로드
    df_train_clean = load_train_dataset(TRAIN_DIR, drop_anomalies=True)
    
    # 2. 3개 그룹 루프 학습 가동
    for col in ['kpx_group_1', 'kpx_group_2', 'kpx_group_3']:
        run_group_training(df_train_clean, col, seq_len=6)
        
    print("\n[Train Success] All group models and scalers saved successfully in saved_models/ folder!")

if __name__ == "__main__":
    main()
