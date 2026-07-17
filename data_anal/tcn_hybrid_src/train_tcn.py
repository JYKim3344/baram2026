import os
import sys
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# 경로 수정 및 모듈 임포트
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from preprocess import load_train_dataset, preprocess_forecast_data, CAPACITIES
from dataset import get_dataloaders, WindPowerWindowDataset
from model import TCNContextEncoder

TRAIN_DIR = "/home/applemango/workspace/baram2026/open_origin/train"
TEST_DIR = "/home/applemango/workspace/baram2026/open_origin/test"
ORIGIN_DIR = "/home/applemango/workspace/baram2026/open_origin"
MODEL_SAVE_DIR = "/home/applemango/workspace/baram2026/data_anal/tcn_hybrid_src/saved_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print("==================== Phase 3: TCN Encoder Pretraining ====================")
    
    # 1. 훈련 데이터 로드
    df = load_train_dataset(TRAIN_DIR, drop_anomalies=False)
    df['kst_dtm'] = pd.to_datetime(df['kst_dtm'])
    
    # 2. 테스트 데이터셋 로드 및 전처리 (임베딩 추출용)
    sub_path = os.path.join(ORIGIN_DIR, "sample_submission.csv")
    df_sub = pd.read_csv(sub_path)
    df_sub['forecast_kst_dtm'] = pd.to_datetime(df_sub['forecast_kst_dtm'])
    
    df_ldaps_test = pd.read_csv(os.path.join(TEST_DIR, "ldaps_test.csv"))
    df_ldaps_test['forecast_kst_dtm'] = pd.to_datetime(df_ldaps_test['forecast_kst_dtm'])
    df_ldaps_hourly = df_ldaps_test.groupby('forecast_kst_dtm').mean(numeric_only=True).reset_index()
    df_ldaps_hourly = df_ldaps_hourly.rename(columns={'forecast_kst_dtm': 'kst_dtm'})
    df_ldaps_clean = preprocess_forecast_data(df_ldaps_hourly)
    df_ldaps_clean = df_ldaps_clean.rename(columns={'kst_dtm': 'forecast_kst_dtm'})
    
    df_test_features = pd.merge(df_sub[['forecast_kst_dtm']], df_ldaps_clean, on='forecast_kst_dtm', how='left')
    
    # 입력 피처 정의
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'wind_speed_calc_sq', 'wind_speed_calc_cu',
        'air_density_proxy', 'wind_power_proxy', 'temp_c', 'is_winter_cold', 'icing_risk_index',
        'wind_speed_calc_lag1', 'wind_speed_calc_lag2', 'wind_speed_calc_roll_mean3', 'wind_speed_calc_roll_std3'
    ]
    
    df_test_features[feature_cols] = df_test_features[feature_cols].interpolate(method='linear').bfill().ffill()
    
    seq_len = 6
    embed_dim = 64
    epochs = 100
    patience = 10
    
    for g in [1, 2, 3]:
        target_col = f"kpx_group_{g}"
        capacity = CAPACITIES[target_col]
        print(f"\n>>> Pretraining TCN for {target_col} on GPU/CPU...")
        
        df_group = df.dropna(subset=[target_col]).reset_index(drop=True)
        
        # DataLoader & 스케일러 획득
        train_loader, val_loader, scaler = get_dataloaders(
            df_group, target_col, feature_cols, capacity, seq_len=seq_len, batch_size=256, is_train=True
        )
        
        # TCN 모델 정의
        model = TCNContextEncoder(num_inputs=len(feature_cols), embed_dim=embed_dim, num_channels=[32, 64]).to(device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        # 훈련 루프
        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                
                optimizer.zero_grad()
                preds = model(X_batch).squeeze(-1)
                loss = criterion(preds, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * X_batch.size(0)
                
            train_loss /= len(train_loader.dataset)
            
            # 검증 평가
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    preds = model(X_batch).squeeze(-1)
                    loss = criterion(preds, y_batch)
                    val_loss += loss.item() * X_batch.size(0)
                    
            val_loss /= len(val_loader.dataset)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, f"tcn_encoder_{target_col}.pth"))
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                print(f"    - Early stopping at epoch {epoch}. Best Val Loss: {best_val_loss:.6f}")
                break
                
        print(f"  * TCN 사전 학습 완료. 최소 검증 손실: {best_val_loss:.6f}")
        
        # -----------------------------------------------------------------
        # 학습 완료된 TCN 인코더 가중치 로드 후 시계열 맥락 임베딩 추출
        # -----------------------------------------------------------------
        model.load_state_dict(torch.load(os.path.join(MODEL_SAVE_DIR, f"tcn_encoder_{target_col}.pth")))
        model.eval()
        
        # 3.1 훈련 데이터 셋 전체 스케일링 및 윈도우 변환
        X_full_raw = df_group[feature_cols].values
        X_full_scaled = scaler.transform(X_full_raw)
        
        # 윈도우 슬라이딩에 따른 전체 예측용 DataLoader 생성
        full_dataset = WindPowerWindowDataset(X_full_scaled, seq_len=seq_len)
        full_loader = DataLoader(full_dataset, batch_size=512, shuffle=False)
        
        embeddings_list = []
        with torch.no_grad():
            for X_batch in full_loader:
                X_batch = X_batch.to(device)
                embeds = model(X_batch, return_embedding=True)
                embeddings_list.append(embeds.cpu().numpy())
                
        embeddings_arr = np.concatenate(embeddings_list, axis=0) # [len - seq_len + 1, embed_dim]
        
        # 첫 5개 시점(seq_len - 1)은 과거 윈도우가 부족하여 연산되지 않으므로, 
        # 첫 번째 연산된 임베딩(Index 0) 벡터를 복사(Backfill)하여 데이터 개수를 완전히 맞춤
        padding_rows = seq_len - 1
        first_embed = embeddings_arr[0:1]
        padded_embeds = np.concatenate([np.repeat(first_embed, padding_rows, axis=0), embeddings_arr], axis=0)
        
        # 임베딩 데이터프레임 생성 및 CSV 저장
        embed_cols = [f"tcn_embed_g{g}_{i:02d}" for i in range(embed_dim)]
        df_embed_train = pd.DataFrame(padded_embeds, columns=embed_cols)
        df_embed_train['kst_dtm'] = df_group['kst_dtm']
        
        train_embed_path = os.path.join(MODEL_SAVE_DIR, f"tcn_embed_train_group{g}.csv")
        df_embed_train.to_csv(train_embed_path, index=False, encoding='utf-8')
        print(f"  * Train Embedding saved (shape: {df_embed_train.shape}) to {train_embed_path}")
        
        # 3.2 테스트 데이터 셋에 대한 임베딩 추출
        X_test_raw = df_test_features[feature_cols].values
        X_test_scaled = scaler.transform(X_test_raw)
        
        test_dataset = WindPowerWindowDataset(X_test_scaled, seq_len=seq_len)
        test_loader = DataLoader(test_dataset, batch_size=512, shuffle=False)
        
        test_embeddings_list = []
        with torch.no_grad():
            for X_batch in test_loader:
                X_batch = X_batch.to(device)
                embeds = model(X_batch, return_embedding=True)
                test_embeddings_list.append(embeds.cpu().numpy())
                
        test_embeddings_arr = np.concatenate(test_embeddings_list, axis=0)
        padded_test_embeds = np.concatenate([np.repeat(test_embeddings_arr[0:1], padding_rows, axis=0), test_embeddings_arr], axis=0)
        
        df_embed_test = pd.DataFrame(padded_test_embeds, columns=embed_cols)
        df_embed_test['forecast_kst_dtm'] = df_test_features['forecast_kst_dtm']
        
        test_embed_path = os.path.join(MODEL_SAVE_DIR, f"tcn_embed_test_group{g}.csv")
        df_embed_test.to_csv(test_embed_path, index=False, encoding='utf-8')
        print(f"  * Test Embedding saved (shape: {df_embed_test.shape}) to {test_embed_path}")
        
        # 스케일러 정보 저장
        with open(os.path.join(MODEL_SAVE_DIR, f"tcn_scaler_group{g}.pkl"), 'wb') as f:
            pickle.dump(scaler, f)

if __name__ == '__main__':
    main()
