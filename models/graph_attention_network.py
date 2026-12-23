import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import sys
import os
from typing import Tuple, Optional, List, Dict

# Add parent directory to path so config can be imported
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

try:
    from statsmodels.tsa.stattools import grangercausalitytests
except ImportError:
    grangercausalitytests = None


class StockGraphBuilder:
    """
    Builds adjacency from sector membership, rolling correlation, and Granger causality.
    """
    def __init__(self, tickers: List[str]):
        self.tickers = tickers
        self.num_nodes = len(tickers)
        self.ticker_to_idx = {ticker: i for i, ticker in enumerate(tickers)}
        
    def build_sector_edges(self, sector_map: Dict[str, str]) -> torch.Tensor:
        """
        Connect stocks that belong to the same sector.
        Returns:
            edge_index: (2, num_edges)
        """
        src_list = []
        dst_list = []
        for i, t1 in enumerate(self.tickers):
            for j, t2 in enumerate(self.tickers):
                if i != j and sector_map.get(t1) == sector_map.get(t2):
                    src_list.append(i)
                    dst_list.append(j)
                    
        if not src_list:
            return torch.empty((2, 0), dtype=torch.long)
        
        return torch.tensor([src_list, dst_list], dtype=torch.long)
        
    def build_correlation_edges(self, returns_df: pd.DataFrame, window: int, threshold: float = 0.5) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Connect stocks with high correlation.
        Returns:
            edge_index: (2, num_edges)
            edge_weight: (num_edges,)
        """
        # Ensure we only use the specified tickers
        valid_cols = [c for c in self.tickers if c in returns_df.columns]
        df = returns_df[valid_cols].tail(window)
        corr_matrix = df.corr().values
        
        src_list, dst_list, weight_list = [], [], []
        for i in range(len(valid_cols)):
            for j in range(len(valid_cols)):
                if i != j and abs(corr_matrix[i, j]) >= threshold:
                    idx_i = self.ticker_to_idx[valid_cols[i]]
                    idx_j = self.ticker_to_idx[valid_cols[j]]
                    src_list.append(idx_i)
                    dst_list.append(idx_j)
                    weight_list.append(corr_matrix[i, j])
                    
        if not src_list:
            return torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.float)
            
        return torch.tensor([src_list, dst_list], dtype=torch.long), torch.tensor(weight_list, dtype=torch.float)
        
    def build_granger_edges(self, returns_df: pd.DataFrame, max_lag: int, p_threshold: float = 0.05) -> torch.Tensor:
        """
        Connect stocks using Granger causality tests.
        Directed edge from stock i to stock j if i Granger-causes j.
        Returns:
            edge_index: (2, num_edges)
        """
        if grangercausalitytests is None:
            # Fallback if statsmodels is not installed
            return torch.empty((2, 0), dtype=torch.long)
            
        valid_cols = [c for c in self.tickers if c in returns_df.columns]
        src_list, dst_list = [], []
        
        for i in range(len(valid_cols)):
            for j in range(len(valid_cols)):
                if i != j:
                    # Does i Granger-cause j? 
                    # test causality: j is affected by i (j is target, i is predictor)
                    data = returns_df[[valid_cols[j], valid_cols[i]]].dropna()
                    if len(data) > max_lag + 10:
                        try:
                            # Suppress output
                            res = grangercausalitytests(data, maxlag=max_lag, verbose=False)
                            # Check p-values of SSR based F test
                            min_p = min([res[lag][0]['ssr_ftest'][1] for lag in range(1, max_lag + 1)])
                            if min_p < p_threshold:
                                idx_i = self.ticker_to_idx[valid_cols[i]]
                                idx_j = self.ticker_to_idx[valid_cols[j]]
                                src_list.append(idx_i)
                                dst_list.append(idx_j)
                        except Exception:
                            pass
                            
        if not src_list:
            return torch.empty((2, 0), dtype=torch.long)
            
        return torch.tensor([src_list, dst_list], dtype=torch.long)
        
    def combine_edges(self, edges_list: List[Tuple[torch.Tensor, Optional[torch.Tensor]]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Combine multiple edge lists into a unified graph.
        Returns:
            unified_edge_index: (2, total_unique_edges)
            unified_edge_attr: (total_unique_edges, num_edge_types)
        """
        # Collect all edges and attributes
        # We will represent edge_attr as a multi-dimensional feature vector.
        # For simplicity, edge_attr = [is_sector, corr_weight, is_granger]
        
        edge_dict = {} # (src, dst) -> [sector_val, corr_val, granger_val]
        
        # 1. Sector edges (idx 0)
        if len(edges_list) > 0 and edges_list[0][0].size(1) > 0:
            ei = edges_list[0][0]
            for e in range(ei.size(1)):
                src, dst = ei[0, e].item(), ei[1, e].item()
                if (src, dst) not in edge_dict:
                    edge_dict[(src, dst)] = [0.0, 0.0, 0.0]
                edge_dict[(src, dst)][0] = 1.0
                
        # 2. Correlation edges (idx 1)
        if len(edges_list) > 1 and edges_list[1][0].size(1) > 0:
            ei, ew = edges_list[1]
            for e in range(ei.size(1)):
                src, dst = ei[0, e].item(), ei[1, e].item()
                if (src, dst) not in edge_dict:
                    edge_dict[(src, dst)] = [0.0, 0.0, 0.0]
                edge_dict[(src, dst)][1] = ew[e].item()
                
        # 3. Granger edges (idx 2)
        if len(edges_list) > 2 and edges_list[2][0].size(1) > 0:
            ei = edges_list[2][0]
            for e in range(ei.size(1)):
                src, dst = ei[0, e].item(), ei[1, e].item()
                if (src, dst) not in edge_dict:
                    edge_dict[(src, dst)] = [0.0, 0.0, 0.0]
                edge_dict[(src, dst)][2] = 1.0
                
        # Also add self-loops
        for i in range(self.num_nodes):
            if (i, i) not in edge_dict:
                edge_dict[(i, i)] = [1.0, 1.0, 1.0] # self-loops have full connectivity
                
        src_list, dst_list, attr_list = [], [], []
        for (src, dst), attr in edge_dict.items():
            src_list.append(src)
            dst_list.append(dst)
            attr_list.append(attr)
            
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(attr_list, dtype=torch.float)
        
        return edge_index, edge_attr


class GATLayer(nn.Module):
    """
    Pure PyTorch implementation of Graph Attention Layer using sparse operations.
    """
    def __init__(self, in_features: int, out_features: int, num_heads: int = 1, 
                 dropout: float = 0.2, alpha: float = 0.2, concat: bool = True):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.concat = concat
        
        # Linear projection
        self.W = nn.Linear(in_features, num_heads * out_features, bias=False)
        
        # Attention parameters for source and destination nodes
        self.a_src = nn.Parameter(torch.empty(size=(1, num_heads, out_features)))
        self.a_dst = nn.Parameter(torch.empty(size=(1, num_heads, out_features)))
        
        self.leakyrelu = nn.LeakyReLU(alpha)
        self.dropout = nn.Dropout(dropout)
        
        # Initialization
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        
    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            h: (num_nodes, in_features)
            edge_index: (2, num_edges)
            edge_attr: (num_edges, attr_dim) - currently ignored in standard GAT, 
                       but could be used for edge-conditioned attention.
        Returns:
            (num_nodes, num_heads * out_features) if concat else (num_nodes, out_features)
        """
        num_nodes = h.size(0)
        
        # 1. Linear Projection: h -> Wh
        Wh = self.W(h).view(num_nodes, self.num_heads, self.out_features)
        
        # 2. Gather source and destination features for each edge
        src, dst = edge_index
        Wh_src = Wh[src]  # (num_edges, num_heads, out_features)
        Wh_dst = Wh[dst]  # (num_edges, num_heads, out_features)
        
        # 3. Compute Attention Scores
        # e_ij = LeakyReLU( a^T [Wh_i || Wh_j] )
        # Optimized: e_ij = LeakyReLU( a_src^T Wh_i + a_dst^T Wh_j )
        e_src = (Wh_src * self.a_src).sum(dim=-1)  # (num_edges, num_heads)
        e_dst = (Wh_dst * self.a_dst).sum(dim=-1)  # (num_edges, num_heads)
        e = self.leakyrelu(e_src + e_dst)
        
        # 4. Sparse Softmax over neighborhood
        # Subtract max for numerical stability (scatter_reduce max is available in newer PyTorch)
        # We will use simple exp and sum if scatter_reduce is not guaranteed, but for stability 
        # we can do dense conversion if the graph is small, or just exp for pure sparse.
        exp_e = torch.exp(e)
        
        # Sum over destination nodes to normalize
        sum_exp_e = torch.zeros(num_nodes, self.num_heads, device=h.device)
        sum_exp_e.scatter_add_(0, dst.unsqueeze(1).expand(-1, self.num_heads), exp_e)
        
        alpha = exp_e / (sum_exp_e[dst] + 1e-16)
        alpha = self.dropout(alpha)
        
        # Optional: weight attention by edge attributes if provided
        if edge_attr is not None:
            # Simple scalar weighting for demonstration
            if edge_attr.dim() > 1:
                weight = edge_attr.mean(dim=1, keepdim=True)  # (num_edges, 1)
            else:
                weight = edge_attr.unsqueeze(1)
            alpha = alpha * weight
            
        # 5. Message Passing (Neighborhood Aggregation)
        msg = Wh_src * alpha.unsqueeze(-1)  # (num_edges, num_heads, out_features)
        
        out = torch.zeros(num_nodes, self.num_heads, self.out_features, device=h.device)
        out.scatter_add_(0, dst.view(-1, 1, 1).expand(-1, self.num_heads, self.out_features), msg)
        
        # 6. Output transformation
        if self.concat:
            out = out.view(num_nodes, self.num_heads * self.out_features)
        else:
            out = out.mean(dim=1)
            
        return out


class StockGAT(nn.Module):
    """
    Multi-layer GAT with residual connections for inter-stock modeling.
    Input: node_features (num_stocks, feature_dim), edge_index, edge_attr
    Output: (num_stocks, gat_hidden_dim) - per-stock relational embeddings
    """
    def __init__(self, in_features: int):
        super(StockGAT, self).__init__()
        
        hidden_dim = config.GAT_HIDDEN_DIM
        num_heads = config.GAT_NUM_HEADS
        num_layers = config.GAT_NUM_LAYERS
        dropout = config.GAT_DROPOUT
        
        self.layers = nn.ModuleList()
        self.residuals = nn.ModuleList()
        
        # First layer
        self.layers.append(GATLayer(in_features, hidden_dim, num_heads, dropout, concat=True))
        self.residuals.append(nn.Linear(in_features, hidden_dim * num_heads))
        
        # Middle layers
        for _ in range(num_layers - 2):
            self.layers.append(GATLayer(hidden_dim * num_heads, hidden_dim, num_heads, dropout, concat=True))
            self.residuals.append(nn.Linear(hidden_dim * num_heads, hidden_dim * num_heads))
            
        # Last layer
        if num_layers > 1:
            self.layers.append(GATLayer(hidden_dim * num_heads, hidden_dim, num_heads=1, dropout=dropout, concat=False))
            self.residuals.append(nn.Linear(hidden_dim * num_heads, hidden_dim))
            
        # If there's only 1 layer, we handle it specially (concat=False in first layer)
        if num_layers == 1:
            self.layers = nn.ModuleList([GATLayer(in_features, hidden_dim, num_heads=1, dropout=dropout, concat=False)])
            self.residuals = nn.ModuleList([nn.Linear(in_features, hidden_dim)])
            
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (num_stocks, feature_dim)
            edge_index: (2, num_edges)
            edge_attr: (num_edges, attr_dim)
        Returns:
            (num_stocks, gat_hidden_dim)
        """
        for i, (layer, res) in enumerate(zip(self.layers, self.residuals)):
            res_x = res(x)
            x = layer(x, edge_index, edge_attr)
            x = x + res_x
            if i < len(self.layers) - 1:
                x = F.elu(x)
                
        return x
