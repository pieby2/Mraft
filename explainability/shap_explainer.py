"""
SHAP Explainer for MRAFT models.
Supports both tree-based and neural network models.
"""

import os
import shap
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Union, List, Tuple, Any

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


class SHAPExplainer:
    """
    Computes and plots SHAP values for tree-based or deep learning models.
    """

    def __init__(self, model: Any, feature_names: List[str]):
        """
        Initialize the explainer.
        
        Args:
            model: The trained model to explain.
            feature_names: List of feature names.
        """
        self.model = model
        self.feature_names = feature_names

    def explain_predictions(self, X: Union[np.ndarray, torch.Tensor, pd.DataFrame], num_samples: int = 100) -> np.ndarray:
        """
        Generate SHAP values for the given data.
        
        Args:
            X: Input data to explain.
            num_samples: Number of background samples to use.
            
        Returns:
            np.ndarray: Computed SHAP values.
        """
        # Determine model type
        if hasattr(self.model, 'tree_') or type(self.model).__name__ in ['XGBClassifier', 'XGBRegressor', 'LGBMClassifier', 'LGBMRegressor', 'RandomForestRegressor']:
            # Tree model
            explainer = shap.TreeExplainer(self.model)
            shap_values = explainer.shap_values(X)
        elif isinstance(self.model, torch.nn.Module):
            # PyTorch model
            self.model.eval()
            if isinstance(X, np.ndarray):
                X_tensor = torch.tensor(X, dtype=torch.float32)
            elif isinstance(X, pd.DataFrame):
                X_tensor = torch.tensor(X.values, dtype=torch.float32)
            else:
                X_tensor = X

            device = next(self.model.parameters()).device
            X_tensor = X_tensor.to(device)
            
            background = X_tensor[:num_samples]
            explainer = shap.DeepExplainer(self.model, background)
            # shap values could be a list for multi-output
            shap_values = explainer.shap_values(X_tensor)
        else:
            # Fallback
            explainer = shap.Explainer(self.model, X[:num_samples])
            shap_values = explainer.shap_values(X)
            
        return shap_values

    def plot_beeswarm(self, shap_values: np.ndarray, X: Union[np.ndarray, pd.DataFrame], save_path: str) -> None:
        """
        Create a beeswarm plot of SHAP values.
        
        Args:
            shap_values: The SHAP values.
            X: The input data.
            save_path: File path to save the plot.
        """
        plt.figure()
        shap.summary_plot(shap_values, X, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    def plot_feature_importance(self, shap_values: np.ndarray, save_path: str, top_n: int = 20) -> None:
        """
        Bar plot of mean |SHAP| values for feature importance.
        
        Args:
            shap_values: The SHAP values array.
            save_path: File path to save the plot.
            top_n: Number of top features to show.
        """
        # Handle multi-class / multi-output SHAP values
        if isinstance(shap_values, list):
            mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        else:
            if len(shap_values.shape) > 2:
                # E.g., (samples, sequence_length, features)
                mean_abs_shap = np.abs(shap_values).mean(axis=(0, 1))
            else:
                mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
        indices = np.argsort(mean_abs_shap)[::-1][:top_n]
        top_features = [self.feature_names[i] for i in indices]
        top_values = mean_abs_shap[indices]

        plt.figure(figsize=(10, 6))
        plt.barh(range(len(top_features)), top_values[::-1], color="steelblue")
        plt.yticks(range(len(top_features)), top_features[::-1])
        plt.xlabel("Mean |SHAP Value| (Impact on Model Output)")
        plt.title("SHAP Feature Importance")
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    def plot_dependence(self, shap_values: np.ndarray, X: Union[np.ndarray, pd.DataFrame], feature_name: str, save_path: str) -> None:
        """
        Plot SHAP dependence for a specific feature.
        
        Args:
            shap_values: The SHAP values array.
            X: The input data.
            feature_name: Name of the feature to plot.
            save_path: File path to save the plot.
        """
        plt.figure()
        if isinstance(shap_values, list):
            sv = shap_values[0] # taking first output class
        else:
            sv = shap_values
            
        shap.dependence_plot(feature_name, sv, X, feature_names=self.feature_names, show=False)
        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path)
        plt.close()

    def plot_force(self, shap_values: np.ndarray, X: Union[np.ndarray, pd.DataFrame], idx: int, save_path: str) -> None:
        """
        Generate and save a force plot for a single prediction.
        
        Args:
            shap_values: The SHAP values array.
            X: The input data.
            idx: Index of the instance to explain.
            save_path: HTML file path to save the interactive plot.
        """
        shap.initjs()
        
        if isinstance(shap_values, list):
            sv = shap_values[0][idx]
            expected_value = 0 # Default placeholder if base value isn't available
        else:
            if len(shap_values.shape) > 2:
                 sv = shap_values[idx].sum(axis=0) # sum over time steps
            else:
                 sv = shap_values[idx]
            expected_value = 0
            
        row_x = X[idx] if isinstance(X, np.ndarray) else X.iloc[idx]
            
        force_plot = shap.force_plot(expected_value, sv, row_x, feature_names=self.feature_names, show=False)
        shap.save_html(save_path, force_plot)

    def get_top_features(self, shap_values: np.ndarray, n: int = 20) -> List[Tuple[str, float]]:
        """
        Returns a list of top N features and their importance score.
        
        Args:
            shap_values: The computed SHAP values.
            n: Number of features to return.
            
        Returns:
            List of (feature_name, importance) tuples.
        """
        if isinstance(shap_values, list):
            mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in shap_values], axis=0)
        else:
            if len(shap_values.shape) > 2:
                mean_abs_shap = np.abs(shap_values).mean(axis=(0, 1))
            else:
                mean_abs_shap = np.abs(shap_values).mean(axis=0)
                
        indices = np.argsort(mean_abs_shap)[::-1][:n]
        return [(self.feature_names[i], float(mean_abs_shap[i])) for i in indices]
