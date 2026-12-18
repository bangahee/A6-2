"""
timeseries/models.py
====================
RNN 계열 예측 모델. 입력 (batch, window, n_features) → 출력 (batch,) 다음 날 값 1개.

    RNNForecaster(cell="lstm" | "gru", attention=False)
        attention=False : 마지막 시점의 은닉 상태로 예측
        attention=True  : 모든 시점의 은닉 상태에 가중치(Attention)를 주어 합한 문맥 벡터로 예측 (보너스)
"""

import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    """각 시점 은닉 상태 h_i의 점수 e_i = vᵀ tanh(W h_i)를 softmax하여 가중합합니다."""

    def __init__(self, hidden):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1, bias=False))

    def forward(self, h):                       # h: (B, T, H)
        w = torch.softmax(self.score(h).squeeze(-1), dim=1)   # (B, T)
        return (w.unsqueeze(-1) * h).sum(dim=1), w


class RNNForecaster(nn.Module):
    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2, cell="lstm", attention=False):
        super().__init__()
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = rnn(n_features, hidden, num_layers=layers, batch_first=True,
                       dropout=dropout if layers > 1 else 0.0)
        self.attn = TemporalAttention(hidden) if attention else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.last_attention = None

    def forward(self, x):
        h, _ = self.rnn(x)                      # (B, T, H)
        if self.attn is not None:
            ctx, self.last_attention = self.attn(h)
        else:
            ctx = h[:, -1]
        return self.head(ctx).squeeze(-1)
