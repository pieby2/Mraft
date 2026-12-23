import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import os

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class GLU(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)

    def forward(self, x):
        return self.fc1(x) * torch.sigmoid(self.fc2(x))


class GatedResidualNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size=None, dropout=0.1, context_size=None):
        super().__init__()
        output_size = output_size or input_size
        self.skip = nn.Linear(input_size, output_size) if input_size != output_size else nn.Identity()
        
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.context = nn.Linear(context_size, hidden_size, bias=False) if context_size is not None else None
        
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        
        self.gate = GLU(hidden_size)
        self.out_proj = nn.Linear(hidden_size, output_size) if hidden_size != output_size else nn.Identity()
        self.norm = nn.LayerNorm(output_size)

    def forward(self, x, context=None):
        residual = self.skip(x)
        
        x = self.fc1(x)
        if context is not None and self.context is not None:
            x = x + self.context(context).unsqueeze(1)
            
        x = self.elu(x)
        x = self.fc2(x)
        x = self.dropout(x)
        x = self.gate(x)
        x = self.out_proj(x)
        
        return self.norm(residual + x)


class VariableSelectionNetwork(nn.Module):
    def __init__(self, num_vars, hidden_size, dropout=0.1):
        super().__init__()
        self.num_vars = num_vars
        
        # Calculate feature weights
        self.weight_network = GatedResidualNetwork(
            input_size=hidden_size * num_vars,
            hidden_size=hidden_size,
            output_size=num_vars,
            dropout=dropout
        )
        
        # Process individual variables
        self.variable_networks = nn.ModuleList([
            GatedResidualNetwork(
                input_size=hidden_size,
                hidden_size=hidden_size,
                output_size=hidden_size,
                dropout=dropout
            )
            for _ in range(num_vars)
        ])

    def forward(self, x):
        # x: (batch_size, seq_len, num_vars, hidden_size)
        b, s, v, h = x.shape
        
        # Flatten num_vars and hidden_size for weight network
        x_flat = x.view(b, s, v * h)
        
        # Get attention weights for variables
        weights = self.weight_network(x_flat)
        weights = torch.softmax(weights, dim=-1).unsqueeze(-1)  # (b, s, v, 1)
        
        # Process each variable through its own network
        processed_vars = []
        for i in range(self.num_vars):
            var = x[:, :, i, :]  # (b, s, h)
            processed_vars.append(self.variable_networks[i](var))
            
        processed_vars = torch.stack(processed_vars, dim=2)  # (b, s, v, h)
        
        # Weight and sum
        out = torch.sum(processed_vars * weights, dim=2)  # (b, s, h)
        return out, weights.squeeze(-1)


class InterpretableMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        assert d_model % num_heads == 0
        
        self.d_k = d_model // num_heads
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)
        
        q = self.q_proj(q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        k = self.k_proj(k).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(v).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights_dropped = self.dropout(attn_weights)
        
        # Compute value sum but keep heads separate for interpretability, though usually they are concatenated
        output = torch.matmul(attn_weights_dropped, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        
        return self.out_proj(output), attn_weights


class TemporalFusionTransformer(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.n_features = n_features
        self.hidden_size = config.TFT_HIDDEN_SIZE
        self.seq_len = config.SEQUENCE_LENGTH
        self.prediction_horizon = config.PREDICTION_HORIZON
        self.num_heads = config.TFT_NUM_HEADS
        
        # Initial projection to hidden size per feature
        self.feature_proj = nn.ModuleList([
            nn.Linear(1, self.hidden_size) for _ in range(n_features)
        ])
        
        self.vsn = VariableSelectionNetwork(
            num_vars=n_features,
            hidden_size=self.hidden_size,
            dropout=config.TFT_DROPOUT
        )
        
        self.lstm_encoder = nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=config.TFT_NUM_LAYERS,
            batch_first=True,
            dropout=config.TFT_DROPOUT if config.TFT_NUM_LAYERS > 1 else 0.0
        )
        
        self.lstm_decoder = nn.LSTM(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            num_layers=config.TFT_NUM_LAYERS,
            batch_first=True,
            dropout=config.TFT_DROPOUT if config.TFT_NUM_LAYERS > 1 else 0.0
        )
        
        self.post_lstm_gate = GLU(self.hidden_size)
        self.post_lstm_norm = nn.LayerNorm(self.hidden_size)
        
        self.attention = InterpretableMultiHeadAttention(
            d_model=self.hidden_size,
            num_heads=self.num_heads,
            dropout=config.TFT_DROPOUT
        )
        
        self.post_attn_gate = GLU(self.hidden_size)
        self.post_attn_norm = nn.LayerNorm(self.hidden_size)
        
        self.decoder_grn = GatedResidualNetwork(
            input_size=self.hidden_size,
            hidden_size=self.hidden_size,
            dropout=config.TFT_DROPOUT
        )
        
        self.final_proj = nn.Linear(self.hidden_size, self.prediction_horizon)
        
    def forward(self, x):
        # x: (batch_size, seq_len, n_features)
        b, s, f = x.shape
        
        # Project features individually
        # Create (batch, seq, feature, hidden)
        projected = []
        for i in range(self.n_features):
            feat = x[:, :, i:i+1]
            projected.append(self.feature_proj[i](feat))
        
        x_proj = torch.stack(projected, dim=2)
        
        # Variable Selection
        vsn_out, feature_importance = self.vsn(x_proj)
        
        # Temporal Processing (LSTM Encoder)
        # Using a simple encoder-decoder setup or just passing through LSTM
        # For simplicity, pass entire sequence through LSTM
        lstm_out, (h_n, c_n) = self.lstm_encoder(vsn_out)
        
        # Apply gate and norm
        gated_lstm = self.post_lstm_gate(lstm_out)
        lstm_out = self.post_lstm_norm(vsn_out + gated_lstm)
        
        # Attention
        attn_out, attn_weights = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Apply gate and norm
        gated_attn = self.post_attn_gate(attn_out)
        attn_out = self.post_attn_norm(lstm_out + gated_attn)
        
        # GRN decoder
        decoder_out = self.decoder_grn(attn_out)
        
        # Final output projection
        # Predict based on the last time step
        output = self.final_proj(decoder_out[:, -1, :])
        
        # Average feature importance across sequence
        mean_feature_importance = feature_importance.mean(dim=1)
        
        return {
            'predictions': output,
            'attention_weights': attn_weights,
            'feature_importance': mean_feature_importance
        }
