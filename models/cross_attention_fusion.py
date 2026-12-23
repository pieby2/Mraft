import torch
import torch.nn as nn
import config

class CrossAttentionFusion(nn.Module):
    """
    Cross-Attention Fusion Module for MRAFT.
    Combines outputs from TFT, Mamba, Stockformer, and GAT branches.
    """
    def __init__(self, in_dims=None, hidden_dim=None, num_heads=None, dropout=None, num_regimes=None):
        super(CrossAttentionFusion, self).__init__()
        
        self.hidden_dim = hidden_dim if hidden_dim is not None else config.FUSION_HIDDEN_DIM
        num_heads = num_heads if num_heads is not None else config.FUSION_NUM_HEADS
        dropout = dropout if dropout is not None else config.FUSION_DROPOUT
        num_regimes = num_regimes if num_regimes is not None else config.HMM_N_STATES
        
        if in_dims is None:
            # Default dimensions based on config if not provided
            in_dims = {
                'tft': config.TFT_HIDDEN_SIZE,
                'mamba': config.MAMBA_D_MODEL,
                'stockformer': config.SF_CNN_CHANNELS[-1] if hasattr(config, 'SF_CNN_CHANNELS') else 256,
                'gat': config.GAT_HIDDEN_DIM
            }
            
        # Projection layers for each branch to map to common FUSION_HIDDEN_DIM
        self.proj_tft = nn.Linear(in_dims['tft'], self.hidden_dim)
        self.proj_mamba = nn.Linear(in_dims['mamba'], self.hidden_dim)
        self.proj_sf = nn.Linear(in_dims['stockformer'], self.hidden_dim)
        self.proj_gat = nn.Linear(in_dims['gat'], self.hidden_dim)
        
        # Multi-head self attention over the 4 branch tokens
        self.attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Layer normalization
        self.norm = nn.LayerNorm(self.hidden_dim)
        
        # Regime-conditioned gating
        # Maps one-hot regime label to 4 weights (one for each branch)
        self.regime_gate = nn.Linear(num_regimes, 4)
        
    def forward(self, branch_outputs: dict, regime_label: torch.Tensor):
        """
        Args:
            branch_outputs: dict with keys 'tft', 'mamba', 'stockformer', 'gat'
                            and values as tensors of shape (B, D_i)
            regime_label: Tensor of shape (B, HMM_N_STATES), one-hot encoded
            
        Returns:
            fused_out: (B, FUSION_HIDDEN_DIM)
            fusion_weights: (B, 4)
        """
        # Project each to hidden_dim
        tft_proj = self.proj_tft(branch_outputs['tft'])          # (B, H)
        mamba_proj = self.proj_mamba(branch_outputs['mamba'])    # (B, H)
        sf_proj = self.proj_sf(branch_outputs['stockformer'])    # (B, H)
        gat_proj = self.proj_gat(branch_outputs['gat'])          # (B, H)
        
        # Stack as sequence of 4 tokens
        # Shape: (B, 4, H)
        tokens = torch.stack([tft_proj, mamba_proj, sf_proj, gat_proj], dim=1)
        
        # Apply Multi-Head Self-Attention
        # Output shape: (B, 4, H)
        attn_out, _ = self.attention(tokens, tokens, tokens)
        
        # Add & Norm
        tokens = self.norm(tokens + attn_out)
        
        # Regime-conditioned gating
        # shape: (B, 4)
        gate_logits = self.regime_gate(regime_label)
        fusion_weights = torch.softmax(gate_logits, dim=-1)
        
        # Modulate attention outputs
        # fusion_weights.unsqueeze(-1) shape: (B, 4, 1)
        # Weighted sum across the 4 tokens
        fused_out = (tokens * fusion_weights.unsqueeze(-1)).sum(dim=1)  # (B, H)
        
        return fused_out, fusion_weights
