"""
Visualizes attention weights from MRAFT's various attention mechanisms.
(Temporal Fusion Transformer, Multi-Head Attention, GAT, etc.)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional

# Set publication quality plotting parameters
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.bbox": "tight"
})

class AttentionVisualizer:
    """
    Visualizer for model attention patterns and fusion weights.
    """

    def __init__(self):
        pass

    def plot_temporal_attention(self, attention_weights: np.ndarray, dates: List[str], save_path: str) -> None:
        """
        Plot a heatmap showing attention across time steps.
        
        Args:
            attention_weights: Attention matrix of shape (seq_len, seq_len) or (heads, seq_len, seq_len).
            dates: List of date strings or indices corresponding to the time steps.
            save_path: File path to save the plot.
        """
        if len(attention_weights.shape) == 3:
            # Average across heads
            attention_weights = attention_weights.mean(axis=0)
            
        if dates is None:
            dates = [str(i) for i in range(attention_weights.shape[-1])]
            
        plt.figure(figsize=(10, 8))
        sns.heatmap(attention_weights, cmap="viridis", xticklabels=dates, yticklabels=dates)
        plt.xlabel("Key Positions (Past Dates)")
        plt.ylabel("Query Positions (Recent Dates)")
        plt.title("Temporal Attention Weights")
        
        # Adjust ticks if there are too many dates
        if len(dates) > 20:
            step = len(dates) // 10
            plt.xticks(np.arange(0, len(dates), step), dates[::step], rotation=45)
            plt.yticks(np.arange(0, len(dates), step), dates[::step], rotation=0)
        else:
            plt.xticks(rotation=45)
            
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    def plot_feature_attention(self, feature_weights: np.ndarray, feature_names: List[str], save_path: str) -> None:
        """
        Bar chart for Variable Selection Network weights (e.g., from TFT).
        
        Args:
            feature_weights: 1D array of feature importance weights.
            feature_names: Names of the features.
            save_path: File path to save the plot.
        """
        indices = np.argsort(feature_weights)[::-1]
        sorted_weights = feature_weights[indices]
        sorted_names = [feature_names[i] for i in indices]

        plt.figure(figsize=(10, 6))
        sns.barplot(x=sorted_weights, y=sorted_names, palette="Blues_r")
        plt.xlabel("Attention Weight")
        plt.ylabel("Feature")
        plt.title("Feature Selection Attention Weights")
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    def plot_multi_head_attention(self, attention_weights: np.ndarray, head_names: Optional[List[str]], save_path: str) -> None:
        """
        Grid of attention patterns for each head.
        
        Args:
            attention_weights: Array of shape (num_heads, seq_len, seq_len).
            head_names: Optional list of names for each head.
            save_path: File path to save the plot.
        """
        num_heads = attention_weights.shape[0]
        cols = int(np.ceil(np.sqrt(num_heads)))
        rows = int(np.ceil(num_heads / cols))
        
        fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
        axes = axes.flatten()
        
        for i in range(num_heads):
            sns.heatmap(attention_weights[i], cmap="magma", ax=axes[i], cbar=False)
            title = head_names[i] if head_names and i < len(head_names) else f"Head {i+1}"
            axes[i].set_title(title)
            axes[i].axis('off')
            
        # Hide any unused subplots
        for j in range(i + 1, len(axes)):
            axes[j].axis('off')
            
        plt.suptitle("Multi-Head Attention Patterns", fontsize=16)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    def plot_fusion_weights(self, fusion_weights: dict, branch_names: List[str], regime_labels: List[str], save_path: str) -> None:
        """
        Shows how much each branch contributed, colored by market regime.
        
        Args:
            fusion_weights: Dictionary mapping branch names to a 1D array of weights (length = num regimes or timestamps).
            branch_names: List of branch names (e.g. 'TFT', 'Mamba', 'Stockformer', 'GAT').
            regime_labels: Labels for the x-axis (e.g. ['Bull', 'Bear', 'Sideways']).
            save_path: File path to save the plot.
        """
        if isinstance(fusion_weights, dict):
            weight_matrix = np.array([fusion_weights[branch] for branch in branch_names])
        else:
            # fusion_weights is (N, 4), regimes is length N. Let's average by unique regime.
            unique_regimes = sorted(list(set(regime_labels)))
            avg_weights = []
            for r in unique_regimes:
                idx = [i for i, x in enumerate(regime_labels) if x == r]
                avg_weights.append(np.mean(np.array(fusion_weights)[idx], axis=0))
            # weight_matrix should be (num_branches, num_unique_regimes)
            weight_matrix = np.array(avg_weights).T
            regime_labels = unique_regimes
            
        plt.figure(figsize=(10, 6))
        # Stacked bar chart or grouped bar chart. Let's do grouped.
        x = np.arange(len(regime_labels))
        width = 0.8 / len(branch_names)
        
        for i, branch in enumerate(branch_names):
            plt.bar(x + i*width - 0.4 + width/2, weight_matrix[i], width, label=branch)
            
        plt.xticks(x, regime_labels, rotation=45)
        plt.xlabel("Market Regime")
        plt.ylabel("Average Fusion Weight")
        plt.title("Cross-Attention Fusion Weights by Regime")
        plt.legend()
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()
