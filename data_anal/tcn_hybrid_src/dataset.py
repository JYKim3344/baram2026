import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

class WindPowerWindowDataset(Dataset):
    """
    TCN 입력용 3D 시계열 슬라이딩 윈도우 데이터셋.
    입력 X: [seq_len, num_features]
    출력 y: 단일 타깃 (윈도우의 마지막 시점의 발전량 비율)
    """
    def __init__(self, X_arr, y_arr=None, seq_len=6):
        self.X = torch.tensor(X_arr, dtype=torch.float32)
        # 추론 시 y가 없는 경우 대응
        self.y = torch.tensor(y_arr, dtype=torch.float32) if y_arr is not None else None
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len + 1

    def __getitem__(self, idx):
        X_seq = self.X[idx : idx + self.seq_len]
        if self.y is not None:
            # 윈도우의 마지막 시점의 타깃 라벨 반환
            y_target = self.y[idx + self.seq_len - 1]
            return X_seq, y_target
        return X_seq

def get_dataloaders(df, target_col, feature_cols, capacity, seq_len=6, batch_size=256, is_train=True, scaler=None):
    """
    학습/검증 세트를 시계열 홀드아웃 분할하여 PyTorch DataLoader로 변환합니다.
    """
    df_clean = df.dropna(subset=[target_col]).reset_index(drop=True)
    
    X_raw = df_clean[feature_cols].values
    y_raw = (df_clean[target_col].values / capacity).clip(0.0, 1.0)
    
    # 훈련 / 검증 분할선 (2024년 1월 1일)
    if is_train:
        train_mask = df_clean['kst_dtm'] < '2024-01-01 00:00:00'
        val_mask = df_clean['kst_dtm'] >= '2024-01-01 00:00:00'
        
        # 피처 스케일러 적용
        if scaler is None:
            scaler = StandardScaler()
            X_train_raw = X_raw[train_mask]
            X_train_scaled = scaler.fit_transform(X_train_raw)
        else:
            X_train_scaled = scaler.transform(X_raw[train_mask])
            
        X_val_scaled = scaler.transform(X_raw[val_mask])
        
        y_train = y_raw[train_mask]
        y_val = y_raw[val_mask]
        
        # 데이터셋 정의
        train_dataset = WindPowerWindowDataset(X_train_scaled, y_train, seq_len=seq_len)
        val_dataset = WindPowerWindowDataset(X_val_scaled, y_val, seq_len=seq_len)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, scaler
    else:
        # 추론 시에는 전체 스케일링된 데이터를 DataLoader로 변환
        assert scaler is not None, "Scaler must be provided for inference mode."
        X_scaled = scaler.transform(X_raw)
        dataset = WindPowerWindowDataset(X_scaled, y_raw, seq_len=seq_len)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        return loader
