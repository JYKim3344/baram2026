import torch
import torch.nn as nn
from torch.utils.data import Dataset

class TSWindowDataset(Dataset):
    def __init__(self, X_arr, y_arr=None, seq_len=6):
        self.X = torch.tensor(X_arr, dtype=torch.float32)
        # 추론 시에는 y_arr가 제공되지 않을 수 있으므로 None 처리 지원
        self.y = torch.tensor(y_arr, dtype=torch.float32) if y_arr is not None else None
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len + 1

    def __getitem__(self, idx):
        X_seq = self.X[idx : idx + self.seq_len]
        if self.y is not None:
            y_target = self.y[idx + self.seq_len - 1]
            return X_seq, y_target
        return X_seq

class TSFeatureTransformer(nn.Module):
    def __init__(self, input_dim, embed_dim=32, num_heads=4, num_layers=2, seq_len=6):
        super(TSFeatureTransformer, self).__init__()
        self.input_projection = nn.Linear(input_dim, embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=embed_dim * 2, 
            dropout=0.1, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim * seq_len, embed_dim)
        self.seq_len = seq_len
        self.embed_dim = embed_dim

    def forward(self, x):
        proj = self.input_projection(x) # [batch_size, seq_len, embed_dim]
        trans_out = self.transformer(proj) # [batch_size, seq_len, embed_dim]
        flat_out = trans_out.reshape(-1, self.seq_len * self.embed_dim)
        embedding = self.fc(flat_out) # [batch_size, embed_dim]
        return embedding
