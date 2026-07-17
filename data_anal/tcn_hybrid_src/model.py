import torch
import torch.nn as nn
from torch.nn.utils import weight_norm

class Chomp1d(nn.Module):
    """
    Causal Convolution을 구현하기 위해 오른쪽 패딩 부분을 잘라내는 모듈.
    """
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size

    def forward(self, x):
        return x[:, :, :-self.chomp_size].contiguous()

class TemporalBlock(nn.Module):
    """
    인과적 마스킹(Causal)과 확장 합성곱(Dilated)이 적용된 Residual Block.
    """
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        
        # 첫 번째 Causal + Dilated Conv 레이어
        self.conv1 = weight_norm(nn.Conv1d(n_inputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        # 두 번째 Causal + Dilated Conv 레이어
        self.conv2 = weight_norm(nn.Conv1d(n_outputs, n_outputs, kernel_size,
                                           stride=stride, padding=padding, dilation=dilation))
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        
        # Residual 연결을 위한 1x1 Conv (입력/출력 차원이 다를 때 매칭)
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()

    def init_weights(self):
        self.conv1.weight.data.normal_(0, 0.01)
        self.conv2.weight.data.normal_(0, 0.01)
        if self.downsample is not None:
            self.downsample.weight.data.normal_(0, 0.01)

    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)

class TemporalConvNet(nn.Module):
    """
    여러 개의 TemporalBlock을 쌓아 올린 TCN 구조.
    """
    def __init__(self, num_inputs, num_channels, kernel_size=2, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        layers = []
        num_levels = len(num_channels)
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            # padding = (kernel_size - 1) * dilation 이어야 Causal이 완벽히 정합됩니다.
            padding = (kernel_size - 1) * dilation_size
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1,
                                     dilation=dilation_size, padding=padding, dropout=dropout)]
            
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class TCNContextEncoder(nn.Module):
    """
    최종 발전량 예측 모델 및 맥락 임베딩 추출기.
    입력 X: [batch_size, seq_len, num_features] -> [batch_size, num_features, seq_len] 로 변환하여 Conv1d 입력.
    """
    def __init__(self, num_inputs, embed_dim=64, num_channels=[32, 64], kernel_size=2, dropout=0.1):
        super(TCNContextEncoder, self).__init__()
        self.tcn = TemporalConvNet(num_inputs, num_channels, kernel_size=kernel_size, dropout=dropout)
        
        # 마지막 레이어의 아웃풋 채널 수
        last_channel = num_channels[-1]
        
        # 맥락 임베딩 추출을 위한 Projection layer
        self.fc_embed = nn.Linear(last_channel, embed_dim)
        
        # 최종 사전 예측을 위한 Regressor layer
        self.fc_out = nn.Linear(embed_dim, 1)
        self.relu = nn.ReLU()

    def forward(self, x, return_embedding=False):
        # x shape: [batch, seq_len, features] -> Conv1d는 [batch, features, seq_len] 형태가 필요
        x = x.transpose(1, 2)
        
        # TCN 통과: [batch, last_channel, seq_len]
        tcn_out = self.tcn(x)
        
        # Causal 시계열의 마지막 시점 t의 출력값 슬라이싱: [batch, last_channel]
        last_step_out = tcn_out[:, :, -1]
        
        # 64차원 맥락 임베딩 추출
        embedding = self.relu(self.fc_embed(last_step_out))
        
        if return_embedding:
            return embedding
            
        # 사전 발전량 타깃 예측
        out = torch.sigmoid(self.fc_out(embedding)) # 0.0 ~ 1.0 비율 예측
        return out
