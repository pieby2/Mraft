import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from hmmlearn.hmm import GaussianHMM
import logging
import sys
import os

# Add project root to path for config import
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

logger = logging.getLogger(__name__)

class RegimeDetector:
    """
    Hidden Markov Model (HMM) based market regime detector.
    Identifies latent market states (e.g., Bull, Bear, Sideways, High-Vol).
    """
    
    def __init__(self):
        self.n_states = config.HMM_N_STATES
        self.window = config.REGIME_FEATURES_WINDOW
        
        self.model = GaussianHMM(
            n_components=self.n_states,
            covariance_type=config.HMM_COVARIANCE_TYPE,
            n_iter=config.HMM_N_ITER,
            random_state=config.SEED
        )
        self.is_fitted = False
        
        # Mapping will be constructed after fitting based on state statistics
        self.state_map = {}

    def _compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes features required for HMM regime detection.
        Features: rolling volatility (21d), rolling return (21d), volume ratio.
        """
        feats = pd.DataFrame(index=df.index)
        
        # 1. Rolling return
        feats['return'] = df['Close'].pct_change()
        feats['roll_return'] = feats['return'].rolling(window=self.window).mean()
        
        # 2. Rolling volatility
        feats['roll_volatility'] = feats['return'].rolling(window=self.window).std()
        
        # 3. Volume ratio (current volume / rolling mean volume)
        if 'Volume' in df.columns:
            roll_vol = df['Volume'].rolling(window=self.window).mean()
            # Add small epsilon to avoid division by zero
            feats['volume_ratio'] = df['Volume'] / (roll_vol + 1e-8)
        else:
            feats['volume_ratio'] = 1.0
            
        feats = feats.dropna()
        return feats

    def fit(self, price_df: pd.DataFrame):
        """
        Fits the HMM model on the computed features.
        
        Args:
            price_df (pd.DataFrame): DataFrame containing 'Close' and 'Volume' columns.
        """
        features_df = self._compute_features(price_df)
        if len(features_df) < self.window:
            logger.error("Not enough data to fit HMM.")
            return
            
        # Features to use for HMM
        X = features_df[['roll_return', 'roll_volatility', 'volume_ratio']].values
        
        self.model.fit(X)
        self.is_fitted = True
        
        # Determine regime names based on means
        self._map_states(X)
        
    def _map_states(self, X: np.ndarray):
        """
        Maps hidden state indices to interpretable names (Bull, Bear, Sideways, High-Vol).
        """
        # Predict all states to calculate stats
        states = self.model.predict(X)
        
        state_stats = []
        for i in range(self.n_states):
            state_mask = (states == i)
            if np.any(state_mask):
                mean_ret = np.mean(X[state_mask, 0])
                mean_vol = np.mean(X[state_mask, 1])
            else:
                mean_ret = 0.0
                mean_vol = 0.0
            state_stats.append({
                'state': i,
                'mean_ret': mean_ret,
                'mean_vol': mean_vol
            })
            
        # Sort states by volatility
        state_stats.sort(key=lambda x: x['mean_vol'])
        
        # Heuristic mapping for 4 states
        if self.n_states == 4:
            # Low volatility states (Sideways, Bull)
            # High volatility states (Bear, High-Vol)
            
            # Lowest vol: Sideways
            sideways_state = state_stats[0]['state']
            
            # Highest vol: High-Vol
            high_vol_state = state_stats[-1]['state']
            
            # Remaining two: check return
            rem = state_stats[1:3]
            rem.sort(key=lambda x: x['mean_ret'], reverse=True)
            
            bull_state = rem[0]['state']
            bear_state = rem[1]['state']
            
            self.state_map = {
                bull_state: 'Bull',
                bear_state: 'Bear',
                sideways_state: 'Sideways',
                high_vol_state: 'High-Vol'
            }
        else:
            # Generic mapping for arbitrary n_states
            for i, stat in enumerate(state_stats):
                self.state_map[stat['state']] = f'Regime_{i}'

    def predict(self, price_df: pd.DataFrame) -> np.ndarray:
        """
        Predicts regime labels for the given data.
        
        Args:
            price_df (pd.DataFrame): DataFrame containing 'Close' and 'Volume' columns.
            
        Returns:
            np.ndarray: Array of regime labels aligned with input dataframe.
                        Pads with -1 for initial rows where features can't be computed.
        """
        if not self.is_fitted:
            logger.error("Model must be fitted before calling predict.")
            return np.full(len(price_df), -1)
            
        features_df = self._compute_features(price_df)
        if len(features_df) == 0:
            return np.full(len(price_df), -1)
            
        X = features_df[['roll_return', 'roll_volatility', 'volume_ratio']].values
        states = self.model.predict(X)
        
        # Pad initial rows
        pad_len = len(price_df) - len(states)
        labels = np.concatenate([np.full(pad_len, -1), states])
        return labels

    def get_regime_name(self, label: int) -> str:
        """Maps integer label to regime name."""
        if label == -1:
            return "Unknown"
        return self.state_map.get(label, f"Regime_{label}")

    def plot_regimes(self, price_series: pd.Series, regimes: np.ndarray, title: str = "Market Regimes"):
        """
        Plots a color-coded price chart based on regimes.
        
        Args:
            price_series (pd.Series): Series of prices.
            regimes (np.ndarray): Array of regime labels.
            title (str): Plot title.
        """
        fig, ax = plt.subplots(figsize=(14, 7))
        
        # Plot base line
        ax.plot(price_series.index, price_series.values, color='black', alpha=0.5, linewidth=1)
        
        # Colors for different regimes
        colors = {
            'Bull': 'green',
            'Bear': 'red',
            'Sideways': 'gray',
            'High-Vol': 'orange',
            'Unknown': 'blue'
        }
        
        # Scatter plot colored by regime
        for label in np.unique(regimes):
            mask = (regimes == label)
            regime_name = self.get_regime_name(label)
            color = colors.get(regime_name, 'purple')
            
            ax.scatter(price_series.index[mask], price_series.values[mask], 
                       c=color, label=regime_name, s=10)
            
        ax.set_title(title, fontsize=16)
        ax.set_ylabel("Price")
        ax.legend()
        plt.tight_layout()
        return fig
