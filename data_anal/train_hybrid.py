import os
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import xgboost as xgb
from sklearn.preprocessing import StandardScaler

# 경로 및 하이퍼파라미터 정의
DATA_DIR = "/home/applemango/workspace/baram2026/open_origin"
TRAIN_DIR = os.path.join(DATA_DIR, "train")
BASE_OUT_DIR = "/home/applemango/workspace/baram2026/data_anal"

CAPACITIES = {
    'kpx_group_1': 21600.0,
    'kpx_group_2': 21600.0,
    'kpx_group_3': 21000.0
}

# -------------------------------------------------------------
# 1. 시계열 데이터셋 구축 (Transformer용 PyTorch Dataset)
# -------------------------------------------------------------
class TSWindowDataset(Dataset):
    def __init__(self, X_arr, y_arr, seq_len=6):
        self.X = torch.tensor(X_arr, dtype=torch.float32)
        self.y = torch.tensor(y_arr, dtype=torch.float32)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len + 1

    def __getitem__(self, idx):
        # seq_len 길이의 시계열 슬라이딩 윈도우 추출
        X_seq = self.X[idx : idx + self.seq_len]
        y_target = self.y[idx + self.seq_len - 1] # 윈도우의 마지막 시점 타깃값
        return X_seq, y_target

# -------------------------------------------------------------
# 2. PyTorch Transformer 특징 추출기 정의
# -------------------------------------------------------------
class TSFeatureTransformer(nn.Module):
    def __init__(self, input_dim, embed_dim=32, num_heads=4, num_layers=2, seq_len=6):
        super(TSFeatureTransformer, self).__init__()
        # 입력 피처 차원을 embedding 차원으로 투영
        self.input_projection = nn.Linear(input_dim, embed_dim)
        
        # Transformer Encoder Block
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=embed_dim * 2, 
            dropout=0.1, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 마지막 출력 차원 매핑
        self.fc = nn.Linear(embed_dim * seq_len, embed_dim)
        self.seq_len = seq_len
        self.embed_dim = embed_dim

    def forward(self, x):
        # x shape: [batch_size, seq_len, input_dim]
        proj = self.input_projection(x) # [batch_size, seq_len, embed_dim]
        trans_out = self.transformer(proj) # [batch_size, seq_len, embed_dim]
        flat_out = trans_out.reshape(-1, self.seq_len * self.embed_dim) # Flatten
        embedding = self.fc(flat_out) # [batch_size, embed_dim]
        return embedding

# -------------------------------------------------------------
# 3. 데이터 로딩 및 전처리 파이프라인
# -------------------------------------------------------------
def load_and_preprocess(drop_anomalies=True):
    print("Loading actual labels and LDAPS forecasts...")
    df_labels = pd.read_csv(os.path.join(TRAIN_DIR, "train_labels.csv"))
    df_labels['kst_dtm'] = pd.to_datetime(df_labels['kst_dtm'])
    
    df_ldaps = pd.read_csv(os.path.join(TRAIN_DIR, "ldaps_train.csv"))
    df_ldaps['kst_dtm'] = pd.to_datetime(df_ldaps['forecast_kst_dtm'])
    
    # 중복 제거 및 시간 정렬
    df_ldaps_hourly = df_ldaps.groupby('kst_dtm').mean(numeric_only=True).reset_index()
    
    # -------------------------------------------------------------
    # 3-1. 기상 도메인 피처 엔지니어링 (벡터 바람 합성, 섭씨 변환, 결빙 조건)
    # -------------------------------------------------------------
    # 지상 10m 격자 바람 성분
    u_cols = [c for c in df_ldaps_hourly.columns if '10u' in c]
    v_cols = [c for c in df_ldaps_hourly.columns if '10v' in c]
    
    # 대표 평균 U, V 벡터 바람 추출
    df_ldaps_hourly['mean_u'] = df_ldaps_hourly[u_cols].mean(axis=1)
    df_ldaps_hourly['mean_v'] = df_ldaps_hourly[v_cols].mean(axis=1)
    
    # U, V를 활용한 합성 풍속 및 풍향 피처 생성
    df_ldaps_hourly['wind_speed_calc'] = np.sqrt(df_ldaps_hourly['mean_u']**2 + df_ldaps_hourly['mean_v']**2)
    df_ldaps_hourly['wind_direction_rad'] = np.arctan2(df_ldaps_hourly['mean_u'], df_ldaps_hourly['mean_v'])
    df_ldaps_hourly['wd_sin'] = np.sin(df_ldaps_hourly['wind_direction_rad'])
    df_ldaps_hourly['wd_cos'] = np.cos(df_ldaps_hourly['wind_direction_rad'])
    
    # 지상 2m 기온 절대온도(K) -> 섭씨(C) 변환
    t_cols = [c for c in df_ldaps_hourly.columns if 'heightAboveGround_2_t' in c]
    df_ldaps_hourly['temp_c'] = df_ldaps_hourly[t_cols].mean(axis=1) - 273.15
    
    # 결빙(Icing) 및 동절기 셧다운 조건 (기온 2도 이하)
    df_ldaps_hourly['is_winter_cold'] = (df_ldaps_hourly['temp_c'] <= 2.0).astype(float)
    # 결빙 위험 지수 (합성풍속 * 결빙조건)
    df_ldaps_hourly['icing_risk_index'] = df_ldaps_hourly['wind_speed_calc'] * df_ldaps_hourly['is_winter_cold']
    
    # 병합
    df = pd.merge(df_labels, df_ldaps_hourly, on='kst_dtm', how='inner')
    df = df.sort_values('kst_dtm').reset_index(drop=True)
    
    # -------------------------------------------------------------
    # 3-2. 기상 피처 결측치(NaN) 선형 보간 및 정제
    # -------------------------------------------------------------
    feature_cols_to_clean = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'temp_c', 
        'is_winter_cold', 'icing_risk_index'
    ]
    df[feature_cols_to_clean] = df[feature_cols_to_clean].interpolate(method='linear')
    df[feature_cols_to_clean] = df[feature_cols_to_clean].bfill().ffill()
    
    # -------------------------------------------------------------
    # 3-3. 이상치 데이터 (0으로 깔리는 셧다운 구간) 식별 및 드롭
    # -------------------------------------------------------------
    if drop_anomalies:
        print("Dropping 21 high-wind zero generation anomalies from train set...")
        df_scada = pd.read_csv(os.path.join(TRAIN_DIR, "scada_vestas_train.csv"))
        df_scada['kst_dtm'] = pd.to_datetime(df_scada['kst_dtm'])
        ws_cols_scada = [f"vestas_wtg{i:02d}_ws" for i in range(1, 13)]
        df_scada['scada_ws'] = df_scada[ws_cols_scada].mean(axis=1)
        df_scada_hourly = df_scada.set_index('kst_dtm')['scada_ws'].resample('1h').mean().reset_index()
        
        df_chk = pd.merge(df, df_scada_hourly, on='kst_dtm', how='inner')
        df_chk['is_zero_anomaly'] = (df_chk['scada_ws'] >= 4.5) & (df_chk['kpx_group_1'] == 0)
        df_chk['block'] = (df_chk['is_zero_anomaly'] != df_chk['is_zero_anomaly'].shift()).cumsum()
        
        anomaly_timestamps = set()
        for block_id, group in df_chk.groupby('block'):
            if group['is_zero_anomaly'].iloc[0] and len(group) >= 6:
                anomaly_timestamps.update(group['kst_dtm'].tolist())
                
        # 셧다운 이상치 구간 행 제거
        df = df[~df['kst_dtm'].isin(anomaly_timestamps)].reset_index(drop=True)
        print(f"Dropped {len(anomaly_timestamps)} anomalous hours.")
        
    return df

# -------------------------------------------------------------
# 4. 트레이닝 메인 루프 (Group 1 예측 기준 예시)
# -------------------------------------------------------------
def train_pipeline(df, target_col='kpx_group_1', seq_len=6, use_weights=True):
    print(f"\n==================== Start Training for {target_col} ====================")
    
    # 4-1. 타깃 컬럼 결측치 존재 시 해당 행 안전 제거 (Group 3 2022년 결측 방어)
    df_train_sub = df.dropna(subset=[target_col]).copy().reset_index(drop=True)
    
    capacity = CAPACITIES[target_col]
    feature_cols = [
        'wind_speed_calc', 'wd_sin', 'wd_cos', 'temp_c', 
        'is_winter_cold', 'icing_risk_index'
    ]
    
    # 4-2. 타깃 스케일링: 0 ~ 1.0 사이 비율로 스케일 다운
    X_raw = df_train_sub[feature_cols].values
    y_raw = (df_train_sub[target_col].values / capacity).clip(0.0, 1.0)
    
    # 피처 스케일링 (Standardization)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    # 4-3. 훈련 / 검증 셋 분할 (시계열 홀드아웃: 마지막 20%를 검증 셋으로)
    split_idx = int(len(df_train_sub) * 0.8)
    
    X_train_raw, X_val_raw = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train_raw, y_val_raw = y_raw[:split_idx], y_raw[split_idx:]
    
    # 4-4. DataLoader 구성
    train_dataset = TSWindowDataset(X_train_raw, y_train_raw, seq_len=seq_len)
    val_dataset = TSWindowDataset(X_val_raw, y_val_raw, seq_len=seq_len)
    
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)
    
    # 4-5. Transformer 모델 초기화 및 학습 (시계열 맥락 피처 학습)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device for Transformer: {device}")
    
    transformer_model = TSFeatureTransformer(input_dim=len(feature_cols), seq_len=seq_len).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(transformer_model.parameters(), lr=0.001)
    
    print("Training Transformer Encoder feature extractor...")
    transformer_model.train()
    for epoch in range(5): # 시간적 맥락 특징 훈련
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = transformer_model(X_batch)
            # 여기서는 편의상 embedding을 Linear 투영하여 타깃 오차 백프로파게이션
            loss = criterion(outputs.mean(dim=1), y_batch) 
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(f"Epoch {epoch+1}/5 - Transformer Loss: {epoch_loss/len(train_loader):.6f}")
        
    # 4-6. 학습된 Transformer로부터 맥락 임베딩 벡터 추출
    transformer_model.eval()
    train_embeddings = []
    val_embeddings = []
    
    with torch.no_grad():
        for X_batch, _ in train_loader:
            X_batch = X_batch.to(device)
            embed = transformer_model(X_batch)
            train_embeddings.append(embed.cpu().numpy())
            
        for X_batch, _ in val_loader:
            X_batch = X_batch.to(device)
            embed = transformer_model(X_batch)
            val_embeddings.append(embed.cpu().numpy())
            
    X_train_embed = np.vstack(train_embeddings)
    X_val_embed = np.vstack(val_embeddings)
    
    # 윈도우 크기 차이로 인한 정렬 조정
    # 윈도우 마지막 인덱스 시점의 기존 스케일 피처와 결합(Concat)
    X_train_final = np.hstack([X_train_raw[seq_len-1:], X_train_embed])
    X_val_final = np.hstack([X_val_raw[seq_len-1:], X_val_embed])
    
    y_train_final = y_train_raw[seq_len-1:]
    y_val_final = y_val_raw[seq_len-1:]
    
    # 4-7. 대용량 발전 구간 샘플 가중치(Sample Weight) 부여 (1.2배)
    if use_weights:
        # 발전량 비율이 50% 이상(0.5)일 때 가중치를 1.25배 부여 (NMAE 밸런스 훼손 방지선)
        train_weights = np.where(y_train_final >= 0.5, 1.25, 1.0)
        print("Sample weighting applied to training set (1.25x for high generation >= 50%).")
    else:
        train_weights = np.ones_like(y_train_final)
        
    # 4-8. XGBoost 회귀 모델 학습
    print("Training XGBoost Regressor with Transformer embeddings...")
    dtrain = xgb.DMatrix(X_train_final, label=y_train_final, weight=train_weights)
    dval = xgb.DMatrix(X_val_final, label=y_val_final)
    
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'seed': 42
    }
    
    evallist = [(dtrain, 'train'), (dval, 'val')]
    bst = xgb.train(params, dtrain, num_boost_round=150, evals=evallist, early_stopping_rounds=15)
    
    # 4-9. 예측 및 역산 복원 테스트
    preds_scaled = bst.predict(dval)
    # 0 ~ 1.0 범위를 원본 발전량(kWh)으로 복원
    preds_raw = preds_scaled * capacity
    actuals_raw = y_val_final * capacity
    
    # 검증 오차율 계산
    mae = np.mean(np.abs(preds_raw - actuals_raw))
    nmae = mae / capacity
    print(f"Validation 결과 - MAE: {mae:.2f} kWh, NMAE: {nmae*100:.4f}%")
    
    return bst, nmae

def main():
    # 이상치 구간 드롭 활성화 상태로 데이터 로드
    df_clean = load_and_preprocess(drop_anomalies=True)
    
    # Group 1 모델 트레이닝
    bst_g1, nmae_g1 = train_pipeline(df_clean, target_col='kpx_group_1', seq_len=6, use_weights=True)
    
    print("\nHybrid Pipeline Training completed successfully!")

if __name__ == "__main__":
    main()
