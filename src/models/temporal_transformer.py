"""Transformer that predicts the next latent state from a window of past ones."""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=2000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float()
                             * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:x.size(0), :] * 0.1
        return self.dropout(x)


class LatentTransformer(nn.Module):
    """Maps a (batch, window, n_features) latent history to the next state."""

    def __init__(self, input_dim, output_dim, d_model=512, nhead=32, num_layers=3,
                 dim_feedforward=2048, dropout=0.2, prediction_window=1):
        super().__init__()
        self.prediction_window = prediction_window

        self.input_embed = nn.Linear(input_dim, d_model)
        self.pos_embed = PositionalEncoding(d_model=d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            activation='gelu', dropout=dropout)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_layer = nn.Linear(d_model, output_dim, bias=True)

    def forward(self, x):
        src = self.input_embed(x)
        src = self.pos_embed(src)
        src = self.encoder(src)

        out = self.output_layer(src)
        out = out[:, -self.prediction_window:, :]
        return out[:, 0, :]
