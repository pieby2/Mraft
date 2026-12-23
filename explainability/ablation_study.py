"""
Ablation study tooling for evaluating MRAFT component contributions.
Generates paper-ready metrics, tables, and plots.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, Any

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


class AblationStudy:
    """
    Tracks and visualizes ablation experiments for the MRAFT architecture.
    """

    def __init__(self, full_model_metrics: Dict[str, float]):
        """
        Initialize with the metrics of the full, non-ablated model.
        
        Args:
            full_model_metrics: Dictionary of metrics (e.g., {'Sharpe Ratio': 1.5, ...})
        """
        self.experiments = {}
        self.experiments['Full Model'] = full_model_metrics
        # Define standard metrics we expect to see
        self.target_metrics = ['Sharpe Ratio', 'Annualized Return', 'Max Drawdown', 'Win Rate']

    def add_ablation(self, name: str, metrics_dict: Dict[str, float]) -> None:
        """
        Store metrics for one ablation experiment (e.g. 'w/o Mamba').
        
        Args:
            name: Name of the ablation variant.
            metrics_dict: Dictionary of performance metrics.
        """
        self.experiments[name] = metrics_dict

    def compute_deltas(self) -> pd.DataFrame:
        """
        Compute performance change from removing each component.
        
        Returns:
            DataFrame showing the delta from the Full Model for each ablation.
        """
        df = pd.DataFrame(self.experiments).T
        
        # Keep only target metrics if they exist
        cols = [c for c in self.target_metrics if c in df.columns]
        if not cols:
             cols = df.columns
             
        df = df[cols]
        full_model = df.loc['Full Model']
        
        deltas = pd.DataFrame(index=df.index, columns=df.columns)
        for idx in df.index:
            if idx == 'Full Model':
                deltas.loc[idx] = 0.0
            else:
                deltas.loc[idx] = df.loc[idx] - full_model
                
        return deltas

    def plot_ablation_results(self, save_path: str) -> None:
        """
        Grouped bar chart showing performance across ablation variants.
        
        Args:
            save_path: File path to save the plot.
        """
        df = pd.DataFrame(self.experiments).T
        cols = [c for c in self.target_metrics if c in df.columns]
        if not cols:
             cols = df.columns
             
        df = df[cols]
        
        # Normalize metrics to be able to plot them on the same y-axis roughly, or use subplots
        # Subplots are better for different scales (e.g. Drawdown vs Sharpe)
        num_metrics = len(cols)
        fig, axes = plt.subplots(num_metrics, 1, figsize=(10, 3*num_metrics), sharex=True)
        if num_metrics == 1:
            axes = [axes]
            
        x = np.arange(len(df.index))
        width = 0.6
        
        colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(df.index)))
        
        for i, metric in enumerate(cols):
            bars = axes[i].bar(x, df[metric], width, color=colors)
            axes[i].set_ylabel(metric)
            axes[i].grid(axis='y', linestyle='--', alpha=0.7)
            
            # Highlight full model
            full_idx = list(df.index).index('Full Model')
            bars[full_idx].set_edgecolor('black')
            bars[full_idx].set_linewidth(2)
            
        axes[-1].set_xticks(x)
        axes[-1].set_xticklabels(df.index, rotation=45, ha='right')
        
        plt.suptitle("Ablation Study Results", y=1.02)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    def generate_latex_table(self) -> str:
        """
        Generate a LaTeX string for the ablation table (paper-ready).
        
        Returns:
            LaTeX formatted string.
        """
        df = pd.DataFrame(self.experiments).T
        cols = [c for c in self.target_metrics if c in df.columns]
        if not cols:
             cols = df.columns
        df = df[cols]
        
        latex = "\\begin{table}[h]\n\\centering\n"
        latex += "\\begin{tabular}{l" + "c" * len(cols) + "}\n\\toprule\n"
        latex += "Model Variant & " + " & ".join(cols) + " \\\\\n\\midrule\n"
        
        for idx in df.index:
            row_str = f"{idx}"
            for col in cols:
                val = df.loc[idx, col]
                # Format to 3 decimal places
                if idx == 'Full Model':
                    row_str += f" & \\textbf{{{val:.3f}}}"
                else:
                    row_str += f" & {val:.3f}"
            row_str += " \\\\\n"
            if idx == 'Full Model':
                latex += "\\midrule\n"
            latex += row_str
            
        latex += "\\bottomrule\n\\end{tabular}\n"
        latex += "\\caption{Ablation Study Results}\n"
        latex += "\\label{tab:ablation}\n\\end{table}"
        
        return latex

    def generate_report(self) -> str:
        """
        Generate a markdown summary report of the ablation study.
        
        Returns:
            Markdown formatted string.
        """
        df = pd.DataFrame(self.experiments).T
        deltas = self.compute_deltas()
        
        report = "# Ablation Study Report\n\n"
        report += "## Absolute Metrics\n"
        report += df.to_markdown() + "\n\n"
        
        report += "## Change from Full Model (Deltas)\n"
        report += deltas.to_markdown() + "\n\n"
        
        # Simple analysis
        report += "## Analysis\n"
        for col in deltas.columns:
            # Assuming higher is better for Sharpe, Return, Win Rate. Lower better for Drawdown.
            best_drop = deltas[col].min() if col != 'Max Drawdown' else deltas[col].max()
            most_impactful = deltas[col].idxmin() if col != 'Max Drawdown' else deltas[col].idxmax()
            
            if most_impactful != 'Full Model':
                 report += f"- **{col}**: The most critical component is `{most_impactful}`, causing a change of {best_drop:.3f} when removed.\n"
                 
        return report
