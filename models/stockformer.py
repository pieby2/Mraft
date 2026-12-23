import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import os

# Add parent directory to path so config can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class MultiScaleCNN1D(nn.Module):
    """
    Parallel 1D conv branches with different kernel sizes, 
    each outputting specified features, concatenated.
    """
    def __init__(self, in_channels: int, out_channels_list: list, kernel_sizes: list):
        super(MultiScaleCNN1D, self).__init__()
        assert len(out_channels_list) == len(kernel_sizes), "Mismatch in channels and kernel sizes"
        
        self.branches = nn.ModuleList()
        for out_channels, kernel_size in zip(out_channels_list, kernel_sizes):
            padding = kernel_size // 2
            branch = nn.Sequential(
                nn.Conv1d(in_channels=in_channels, out_channels=out_channels, 
                          kernel_size=kernel_size, padding=padding),
                nn.BatchNorm1d(out_channels),
                nn.GELU()
            )
            self.branches.append(branch)
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, in_channels, seq_len)
        Returns:
            (batch, total_out_channels, seq_len)
        """
        outputs = [branch(x) for branch in self.branches]
        return torch.cat(outputs, dim=1)


class PositionalEncoding(nn.Module):
    """
    Standard sinusoidal positional encoding.
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        # Handle odd d_model
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)
            
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len, :]
        return x


class StockformerEncoder(nn.Module):
    """
    CNN feature extraction -> positional encoding -> TransformerEncoder layers
    """
    def __init__(self, in_features: int, d_model: int, nhead: int, num_layers: int, dropout: float = 0.1):
        super(StockformerEncoder, self).__init__()
        
        self.cnn = MultiScaleCNN1D(
            in_channels=in_features,
            out_channels_list=config.SF_CNN_CHANNELS,
            kernel_sizes=config.SF_CNN_KERNEL_SIZES
        )
        
        cnn_out_dim = sum(config.SF_CNN_CHANNELS)
        self.proj = nn.Linear(cnn_out_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model=d_model, max_len=config.SEQUENCE_LENGTH * 2)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model * 4, 
            dropout=dropout, 
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features)
        Returns:
            (batch, seq_len, d_model)
        """
        # CNN expects (batch, channels, seq_len)
        x = x.transpose(1, 2)
        x = self.cnn(x)
        # Convert back to (batch, seq_len, channels)
        x = x.transpose(1, 2)
        
        x = self.proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        
        return x


class Stockformer(nn.Module):
    """
    Stockformer main class.
    Input: (batch, seq_len, n_features)
    Output: (batch, hidden_dim) - pooled representation
    """
    def __init__(self, in_features: int, hidden_dim: int = 128):
        super(Stockformer, self).__init__()
        self.hidden_dim = hidden_dim
        
        # We will use hidden_dim as the d_model for the transformer
        self.encoder = StockformerEncoder(
            in_features=in_features,
            d_model=hidden_dim,
            nhead=config.SF_TRANSFORMER_HEADS,
            num_layers=config.SF_TRANSFORMER_LAYERS,
            dropout=config.SF_DROPOUT
        )
        
        # Attention pooling to get a single vector representation per sequence
        self.attn_pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, n_features)
        Returns:
            (batch, hidden_dim)
        """
        seq_out = self.encoder(x)  # (batch, seq_len, hidden_dim)
        
        attn_weights = self.attn_pool(seq_out)  # (batch, seq_len, 1)
        pooled_out = torch.sum(seq_out * attn_weights, dim=1)  # (batch, hidden_dim)
        
        return pooled_out
