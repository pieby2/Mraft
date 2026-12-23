"""
MRAFT Configuration — All hyperparameters and experiment settings.

Multi-Resolution Adaptive Fusion Trader
"""

import os
import torch

# ============================================================================
# DEVICE CONFIGURATION
# ============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_WORKERS = 0 if os.name == 'nt' else 4  # Windows compatibility
SEED = 42

# ============================================================================
# DATA CONFIGURATION
# ============================================================================
# Indian stocks (relevant to CreditXchange.AI)
STOCK_TICKERS = [
    "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "KOTAKBANK.NS", "AXISBANK.NS",
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HINDUNILVR.NS", "ITC.NS",
]
BENCHMARK_TICKER = "^NSEI"  # NIFTY 50 Index

# Sector mapping for Graph Attention Network
SECTOR_MAP = {
    "HDFCBANK.NS": "Banking", "ICICIBANK.NS": "Banking", "SBIN.NS": "Banking",
    "KOTAKBANK.NS": "Banking", "AXISBANK.NS": "Banking",
    "RELIANCE.NS": "Energy", "TCS.NS": "IT", "INFY.NS": "IT",
    "HINDUNILVR.NS": "FMCG", "ITC.NS": "FMCG",
}

DATA_START_DATE = "2015-01-01"
DATA_END_DATE = "2025-12-31"
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================
SMA_PERIODS = [10, 20, 50, 200]
EMA_PERIODS = [12, 26]
RSI_PERIOD = 14
ATR_PERIOD = 14
BOLLINGER_PERIOD = 20
BOLLINGER_STD = 2
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
ROC_PERIODS = [5, 10, 21]
RETURN_PERIODS = [1, 5, 10, 21]
VOLATILITY_WINDOWS = [10, 21]

# ============================================================================
# CEEMD DECOMPOSITION
# ============================================================================
CEEMD_NUM_TRIALS = 100
CEEMD_NOISE_WIDTH = 0.05
CEEMD_MAX_IMFS = 8
# IMF grouping: indices of IMFs for each band
TREND_IMFS = slice(-3, None)       # Last 3 IMFs (lowest frequency)
CYCLE_IMFS = slice(2, -3)          # Middle IMFs
NOISE_IMFS = slice(0, 2)           # First 2 IMFs (highest frequency, discarded)

# ============================================================================
# HMM REGIME DETECTION
# ============================================================================
HMM_N_STATES = 4  # Bull, Bear, Sideways, High-Vol
HMM_N_ITER = 100
HMM_COVARIANCE_TYPE = "full"
REGIME_FEATURES_WINDOW = 21  # Rolling window for regime feature computation

# ============================================================================
# SEQUENCE / WINDOW CONFIGURATION
# ============================================================================
SEQUENCE_LENGTH = 60          # Look-back window (trading days)
PREDICTION_HORIZON = 5        # Predict 5 days ahead
BATCH_SIZE = 64
NUM_EPOCHS = 100
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-3
EARLY_STOPPING_PATIENCE = 10

# ============================================================================
# TEMPORAL FUSION TRANSFORMER
# ============================================================================
TFT_HIDDEN_SIZE = 64
TFT_NUM_HEADS = 4
TFT_DROPOUT = 0.25
TFT_NUM_LAYERS = 2
TFT_QUANTILES = [0.1, 0.5, 0.9]

# ============================================================================
# BIDIRECTIONAL MAMBA S6
# ============================================================================
MAMBA_D_MODEL = 64
MAMBA_D_STATE = 16          # SSM state dimension
MAMBA_D_CONV = 4            # Local convolution width
MAMBA_EXPAND_FACTOR = 2     # Inner dimension expansion
MAMBA_NUM_LAYERS = 2
MAMBA_DROPOUT = 0.25

# ============================================================================
# STOCKFORMER (1D-CNN + TRANSFORMER)
# ============================================================================
SF_CNN_CHANNELS = [64, 128, 256]
SF_CNN_KERNEL_SIZES = [3, 5, 7]
SF_TRANSFORMER_HEADS = 4
SF_TRANSFORMER_LAYERS = 2
SF_DROPOUT = 0.1

# ============================================================================
# GRAPH ATTENTION NETWORK
# ============================================================================
GAT_HIDDEN_DIM = 64
GAT_NUM_HEADS = 4
GAT_NUM_LAYERS = 2
GAT_DROPOUT = 0.2
CORRELATION_WINDOW = 63     # Rolling correlation for dynamic edges
GRANGER_MAX_LAG = 5
GRANGER_P_THRESHOLD = 0.05

# ============================================================================
# CROSS-ATTENTION FUSION
# ============================================================================
FUSION_HIDDEN_DIM = 128
FUSION_NUM_HEADS = 8
FUSION_DROPOUT = 0.25

# ============================================================================
# PREDICTION HEAD & LOSS
# ============================================================================
STOCKTAN_ALPHA = 200.0     # Scaled for decimal 5-day returns (~0.01-0.05) so tanh gives meaningful gradients
STOCKTAN_LAMBDA = 0.6      # Weight: 0.6 * StockTan + 0.4 * SmoothL1
NUM_CLASSES = 3             # BUY, HOLD, SELL
SIGNAL_THRESHOLD = 0.002   # Min predicted return to trigger BUY/SELL

# ============================================================================
# DRL ENSEMBLE
# ============================================================================
DRL_TOTAL_TIMESTEPS = 200_000
DRL_LEARNING_RATE = 3e-4
DRL_GAMMA = 0.99            # Discount factor
DRL_REWARD_SCALING = 1e-4
DRL_INITIAL_CAPITAL = 1_000_000  # INR
DRL_TRANSACTION_COST = 0.001     # 0.1% per trade
DRL_MAX_STOCK_HOLDINGS = 100     # Max shares per stock
DRL_TURBULENCE_THRESHOLD = 140   # Turbulence index threshold

# ============================================================================
# BACKTESTING
# ============================================================================
BACKTEST_INITIAL_CAPITAL = 1_000_000
BACKTEST_TRANSACTION_COST = 0.001   # 0.1%
BACKTEST_SLIPPAGE = 0.0005          # 0.05%
WALK_FORWARD_TRAIN_DAYS = 756       # ~3 years
WALK_FORWARD_TEST_DAYS = 63         # ~3 months
WALK_FORWARD_STEP_DAYS = 63         # Slide by 3 months

# ============================================================================
# RISK MANAGEMENT
# ============================================================================
RISK_MAX_DRAWDOWN = 0.15           # 15% max drawdown
RISK_MAX_POSITION_PCT = 0.20       # 20% max in single stock
RISK_DAILY_LOSS_LIMIT = 0.03       # 3% daily loss limit
RISK_STOP_LOSS_ATR_MULT = 2.0     # Stop loss = 2 × ATR
RISK_TAKE_PROFIT_ATR_MULT = 3.0   # Take profit = 3 × ATR
RISK_KELLY_FRACTION = 0.5          # Half-Kelly for conservatism
RISK_COOLDOWN_DAYS = 10            # Days to pause after max drawdown hit

# ============================================================================
# PATHS
# ============================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "saved_data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "saved_models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "results", "plots")

# MLflow
MLFLOW_EXPERIMENT_NAME = "MRAFT"
MLFLOW_TRACKING_URI = os.path.join(PROJECT_ROOT, "mlruns")

# Create directories
for d in [DATA_DIR, MODEL_DIR, RESULTS_DIR, PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)
