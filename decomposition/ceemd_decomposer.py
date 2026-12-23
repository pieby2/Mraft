import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PyEMD import CEEMDAN
import logging
import sys
import os

# Add project root to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)

class CEEMDDecomposer:
    """
    Complete Ensemble Empirical Mode Decomposition with Adaptive Noise (CEEMDAN).
    Decomposes financial time series into Intrinsic Mode Functions (IMFs) and
    groups them into noise, cycle, and trend bands.
    """
    
    def __init__(self):
        self.ceemdan = CEEMDAN(
            trials=config.CEEMD_NUM_TRIALS,
            epsilon=config.CEEMD_NOISE_WIDTH,
            max_imf=config.CEEMD_MAX_IMFS,
            parallel=False,
        )
        np.random.seed(config.SEED)
        
    def decompose(self, series: np.ndarray) -> dict:
        """
        Decomposes a single 1D series into grouped bands.
        
        Args:
            series (np.ndarray): 1D array of price/return data.
            
        Returns:
            dict: Contains 'imfs', 'trend_band', 'cycle_band', 'noise_band', 'residual'
        """
        if len(series) < 10:
            logger.warning("Series too short for meaningful CEEMDAN decomposition.")
            return self._fallback_decomposition(series)
            
        # Ensure array is contiguous and float64
        S = np.ascontiguousarray(series, dtype=np.float64)
        
        try:
            # imfs will be of shape (n_imfs, len(series))
            # PyEMD's CEEMDAN returns IMFs and the residual as the last row
            imfs = self.ceemdan(S)
        except Exception as e:
            logger.error(f"CEEMDAN decomposition failed: {e}")
            return self._fallback_decomposition(series)
            
        num_imfs = imfs.shape[0]
        
        if num_imfs < 4:
            trend_band = imfs[-1] if num_imfs > 0 else S
            cycle_band = imfs[1] if num_imfs > 2 else np.zeros_like(S)
            noise_band = imfs[0] if num_imfs > 1 else np.zeros_like(S)
            residual = imfs[-1] if num_imfs > 0 else S
        else:
            # Apply config slices
            trend_imfs = imfs[config.TREND_IMFS]
            cycle_imfs = imfs[config.CYCLE_IMFS]
            noise_imfs = imfs[config.NOISE_IMFS]
            
            trend_band = np.sum(trend_imfs, axis=0) if len(trend_imfs) > 0 else np.zeros_like(S)
            cycle_band = np.sum(cycle_imfs, axis=0) if len(cycle_imfs) > 0 else np.zeros_like(S)
            noise_band = np.sum(noise_imfs, axis=0) if len(noise_imfs) > 0 else np.zeros_like(S)
            residual = imfs[-1]
            
        return {
            'imfs': imfs,
            'trend_band': trend_band,
            'cycle_band': cycle_band,
            'noise_band': noise_band,
            'residual': residual
        }
        
    def _fallback_decomposition(self, series: np.ndarray) -> dict:
        """Fallback when decomposition fails."""
        S = np.asarray(series)
        z = np.zeros_like(S)
        return {
            'imfs': np.array([S]),
            'trend_band': S,
            'cycle_band': z,
            'noise_band': z,
            'residual': S
        }
        
    def decompose_dataframe(self, df: pd.DataFrame, columns: list = ['Close']) -> dict:
        """
        Decomposes specified columns of a DataFrame.
        
        Args:
            df (pd.DataFrame): Input dataframe.
            columns (list): List of column names to decompose.
            
        Returns:
            dict: Dictionary mapping column names to their decomposition dicts.
        """
        results = {}
        for col in columns:
            if col in df.columns:
                series = df[col].values
                results[col] = self.decompose(series)
            else:
                logger.warning(f"Column {col} not found in DataFrame.")
        return results
        
    def reconstruct(self, bands_dict: dict, include_trend: bool = True, 
                    include_cycle: bool = True, include_noise: bool = False) -> np.ndarray:
        """
        Reconstruct signal from selected bands.
        
        Args:
            bands_dict (dict): Dictionary returned by `decompose`.
            include_trend (bool): Whether to include trend band.
            include_cycle (bool): Whether to include cycle band.
            include_noise (bool): Whether to include noise band.
            
        Returns:
            np.ndarray: Reconstructed signal.
        """
        recon = np.zeros_like(bands_dict['trend_band'])
        if include_trend:
            recon += bands_dict['trend_band']
        if include_cycle:
            recon += bands_dict['cycle_band']
        if include_noise:
            recon += bands_dict['noise_band']
        return recon
        
    def plot_decomposition(self, series: np.ndarray, imfs: np.ndarray, title: str = "CEEMDAN Decomposition"):
        """
        Plots the original series and all its IMFs.
        
        Args:
            series (np.ndarray): Original time series.
            imfs (np.ndarray): IMFs returned by decompose.
            title (str): Plot title.
        """
        num_imfs = imfs.shape[0]
        fig, axes = plt.subplots(num_imfs + 1, 1, figsize=(12, 2 * (num_imfs + 1)), sharex=True)
        
        axes[0].plot(series, 'r')
        axes[0].set_title("Original Signal")
        axes[0].set_ylabel("Amplitude")
        
        for i in range(num_imfs):
            axes[i+1].plot(imfs[i], 'b')
            if i == num_imfs - 1:
                axes[i+1].set_title("Residual")
            else:
                axes[i+1].set_title(f"IMF {i+1}")
            axes[i+1].set_ylabel("Amplitude")
            
        plt.suptitle(title, fontsize=16)
        plt.tight_layout()
        plt.subplots_adjust(top=0.95)
        return fig
