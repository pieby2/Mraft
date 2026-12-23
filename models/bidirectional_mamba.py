import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import sys
import os

# Add parent directory to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config


class SelectiveSSM(nn.Module):
    def __init__(self, d_inner, d_state, dt_rank):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank

        # Projections for Δ, B, C
        self.x_proj = nn.Linear(d_inner, dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)

        # Initialize A matrix (d_inner, d_state)
        A = torch.arange(1, d_state + 1).float().repeat(d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))

        # Initialize D parameter
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x):
        # x: (batch_size, seq_len, d_inner)
        b, l, d_in = x.shape
        
        # 1. State projections
        x_proj = self.x_proj(x)
        # Split into Δ, B, C
        delta, B, C = torch.split(
            x_proj, 
            [self.dt_rank, self.d_state, self.d_state], 
            dim=-1
        )
        
        delta = F.softplus(self.dt_proj(delta)) # (b, l, d_in)
        
        A = -torch.exp(self.A_log.float()) # (d_in, d_state)
        
        # We need to compute the selective scan here
        # Since we are in pure PyTorch, we have to do it iteratively
        
        # deltaA: (b, l, d_in, d_state)
        deltaA = torch.exp(delta.unsqueeze(-1) * A)
        # deltaB: (b, l, d_in, d_state)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)
        
        # h: (b, d_in, d_state)
        h = torch.zeros(b, d_in, self.d_state, device=x.device)
        y_list = []
        
        for t in range(l):
            xt = x[:, t, :].unsqueeze(-1) # (b, d_in, 1)
            dB_t = deltaB[:, t, :, :] # (b, d_in, d_state)
            dA_t = deltaA[:, t, :, :] # (b, d_in, d_state)
            
            # Update state
            h = dA_t * h + dB_t * xt
            
            # Compute output
            C_t = C[:, t, :].unsqueeze(1) # (b, 1, d_state)
            
            y_t = torch.sum(h * C_t, dim=-1) # (b, d_in)
            y_list.append(y_t)
            
        y = torch.stack(y_list, dim=1) # (b, l, d_in)
        
        # Add skip connection D
        y = y + x * self.D
        
        return y


class MambaBlock(nn.Module):
    def __init__(self, d_model, d_state, d_conv, expand):
        super().__init__()
        d_inner = int(expand * d_model)
        dt_rank = math.ceil(d_model / 16)
        
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)
        
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=d_inner,
            padding=d_conv - 1
        )
        
        self.activation = nn.SiLU()
        self.ssm = SelectiveSSM(d_inner, d_state, dt_rank)
        
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        
    def forward(self, x):
        b, l, d = x.shape
        
        # x_and_res: (b, l, d_inner * 2)
        x_and_res = self.in_proj(x)
        x_in, res = x_and_res.chunk(2, dim=-1)
        
        # 1D Conv (needs channel first)
        x_in = x_in.transpose(1, 2)
        x_in = self.conv1d(x_in)[:, :, :l] # truncate padding
        x_in = x_in.transpose(1, 2)
        
        x_in = self.activation(x_in)
        x_ssm = self.ssm(x_in)
        
        # Gating
        out = x_ssm * self.activation(res)
        
        # Output projection
        return self.out_proj(out)


class BidirectionalMamba(nn.Module):
    def __init__(self, d_model=None, d_state=None, d_conv=None, expand=None, num_layers=None, dropout=None):
        super().__init__()
        
        # Default to config values if not provided
        self.d_model = d_model if d_model is not None else config.MAMBA_D_MODEL
        self.d_state = d_state if d_state is not None else config.MAMBA_D_STATE
        self.d_conv = d_conv if d_conv is not None else config.MAMBA_D_CONV
        self.expand = expand if expand is not None else config.MAMBA_EXPAND_FACTOR
        self.num_layers = num_layers if num_layers is not None else config.MAMBA_NUM_LAYERS
        self.dropout_rate = dropout if dropout is not None else config.MAMBA_DROPOUT
        
        # Forward layers
        self.forward_layers = nn.ModuleList([
            MambaBlock(self.d_model, self.d_state, self.d_conv, self.expand)
            for _ in range(self.num_layers)
        ])
        
        # Backward layers
        self.backward_layers = nn.ModuleList([
            MambaBlock(self.d_model, self.d_state, self.d_conv, self.expand)
            for _ in range(self.num_layers)
        ])
        
        self.norms_fwd = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(self.num_layers)])
        self.norms_bwd = nn.ModuleList([nn.LayerNorm(self.d_model) for _ in range(self.num_layers)])
        
        self.dropout = nn.Dropout(self.dropout_rate)
        
        # Projection from bidirectional concat (2*d_model) to d_model
        self.final_proj = nn.Linear(self.d_model * 2, self.d_model)
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # x: (batch_size, seq_len, d_model)
        x_fwd = x
        x_bwd = torch.flip(x, dims=[1])
        
        for i in range(self.num_layers):
            # Forward pass
            res_fwd = x_fwd
            x_fwd = self.norms_fwd[i](x_fwd)
            x_fwd = self.forward_layers[i](x_fwd)
            x_fwd = self.dropout(x_fwd) + res_fwd
            
            # Backward pass
            res_bwd = x_bwd
            x_bwd = self.norms_bwd[i](x_bwd)
            x_bwd = self.backward_layers[i](x_bwd)
            x_bwd = self.dropout(x_bwd) + res_bwd
            
        # Flip backward output to match sequence order
        x_bwd = torch.flip(x_bwd, dims=[1])
        
        # Concatenate forward and backward representations
        out = torch.cat([x_fwd, x_bwd], dim=-1)
        
        # Project back to d_model
        out = self.final_proj(out)
        
        return out
