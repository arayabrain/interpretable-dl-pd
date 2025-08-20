import torch
from torch import nn
import numpy as np
import torch.nn.functional as F

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, num_classes=2):
        super(LSTMClassifier, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        out, _ = self.lstm(x)  # out: (batch, seq_len, hidden_dim)
        last_hidden = out[:, -1, :]  # Use last time-step
        return self.classifier(last_hidden)

#TODO: closer review of below models...
class LSTMAttentionClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, num_classes=2):
        super(LSTMAttentionClassifier, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.attention = nn.Linear(hidden_dim, 1)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim)

        # Apply attention mechanism
        attn_scores = self.attention(lstm_out)  # (batch, seq_len, 1)
        attn_weights = torch.softmax(attn_scores, dim=1)  # normalize over time steps
        context = (lstm_out * attn_weights).sum(dim=1)  # (batch, hidden_dim)

        return self.classifier(context)

class BiLSTMAttentionClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, num_classes=2):
        super(BiLSTMAttentionClassifier, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, bidirectional=True)
        self.attention = nn.Linear(hidden_dim * 2, 1)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim*2)
        attn_scores = self.attention(lstm_out)
        attn_weights = torch.softmax(attn_scores, dim=1)
        context = (lstm_out * attn_weights).sum(dim=1)
        return self.classifier(context)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return x

class TransformerClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_layers=2, num_classes=2, num_heads=4, dropout=0.1):
        super().__init__()

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim)

        encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=num_heads, dropout=dropout)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)  # (batch, seq_len, hidden_dim)

        # Use the mean over time as summary
        pooled = x.mean(dim=1)
        return self.classifier(pooled)

class LSTMCNNClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes, lstm_layers=1, dropout=0.3, kernel_size=3, cnn_out_channels=64):
        super(LSTMCNNClassifier, self).__init__()
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=lstm_layers, 
                            batch_first=True, dropout=dropout, bidirectional=False)
        
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=hidden_dim, out_channels=cnn_out_channels, kernel_size=kernel_size),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1)
        )
        
        self.fc = nn.Linear(cnn_out_channels, num_classes)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)  # shape: (batch, seq_len, hidden_dim)
        conv_input = lstm_out.permute(0, 2, 1)  # shape: (batch, hidden_dim, seq_len)
        cnn_out = self.cnn(conv_input).squeeze(-1)  # shape: (batch, cnn_out_channels)
        out = self.fc(cnn_out)  # shape: (batch, num_classes)
        return out

def get_dropout(mode, p):
    if mode == "dropout":
        return nn.Dropout(p)
    elif mode == "spatial":
        return nn.Dropout2d(p)
    else:
        return nn.Identity()

class ConvBlock(nn.Module):
    def __init__(
        self,
        k: int,
        D1: int,
        D2: int,
        ksize: int = 3,
        drop_mode: str = "dropout",
        p_drop: float = 0.1,
    ) -> None:
        super().__init__()

        self.k = k
        self.D2 = D2
        self.in_channels = D1 if k == 0 else D2

        self.conv0 = nn.Conv1d(
            in_channels=self.in_channels,
            out_channels=self.D2,
            kernel_size=ksize,
            padding="same",
            dilation=2 ** ((2 * k) % 5),
        )
        self.batchnorm0 = nn.BatchNorm1d(num_features=self.D2)
        self.conv1 = nn.Conv1d(
            in_channels=self.D2,
            out_channels=self.D2,
            kernel_size=ksize,
            padding="same",
            dilation=2 ** ((2 * k + 1) % 5),
        )
        self.batchnorm1 = nn.BatchNorm1d(num_features=self.D2)
        self.conv2 = nn.Conv1d(
            in_channels=self.D2,
            out_channels=2 * self.D2,
            kernel_size=ksize,
            padding="same",
            dilation=2,
        )
        self.dropout = get_dropout(drop_mode, p_drop)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if self.k == 0:
            X = self.conv0(X)
        else:
            X = self.conv0(X) + X  # skip connection?

        X = F.gelu(self.batchnorm0(X))

        X = self.conv1(X) + X  # skip connection?
        X = F.gelu(self.batchnorm1(X))

        X = self.conv2(X)
        X = F.glu(X, dim=-2)

        return self.dropout(X)

class ConvBlockClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=64, num_blocks=3, drop_mode="dropout", p_drop=0.1):
        super().__init__()

        self.blocks = nn.ModuleList([
            ConvBlock(i, input_dim if i == 0 else hidden_dim, hidden_dim,
                      drop_mode=drop_mode, p_drop=p_drop) for i in range(num_blocks)
        ])
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        #MLP style classifier instead of a linear layer
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, num_classes)
        )
        #TODO testing above - below is previous implementation, for ref, delete later
        '''
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            ConvBlock(i, hidden_dim, hidden_dim,
                      drop_mode=drop_mode, p_drop=p_drop) for i in range(num_blocks)
        ])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(hidden_dim, num_classes)'''

    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        #TODO prev, remove.. x = self.input_proj(x)
        x = x.permute(0, 2, 1)
        for block in self.blocks:
            x = block(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x)