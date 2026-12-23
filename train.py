"""
MRAFT Training Pipeline

Handles dataset creation, model initialization, and training loop
with early stopping and checkpoint saving.
"""

import os
import sys
import json
import time
import logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm
try:
    import mlflow
    import mlflow.pytorch
except ImportError:
    mlflow = None

import config
from data.data_pipeline import DataPipeline
from data.feature_engineering import FeatureEngineer
from decomposition.ceemd_decomposer import CEEMDDecomposer
from decomposition.regime_detector import RegimeDetector
from models.temporal_fusion_transformer import TemporalFusionTransformer
from models.bidirectional_mamba import BidirectionalMamba
from models.stockformer import Stockformer
from models.graph_attention_network import StockGraphBuilder, StockGAT
from models.cross_attention_fusion import CrossAttentionFusion
from models.prediction_head import PredictionHead, StockTanLoss

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# DATASET
# ============================================================================
class MRAFTDataset(Dataset):
    """
    Prepares sequences of features + labels for the MRAFT model.

    Each sample is a (sequence_length) window of features, with the label
    being the forward return over prediction_horizon days.
    """

    def __init__(self, features_df: pd.DataFrame, prices_df: pd.DataFrame,
                 regime_labels: np.ndarray,
                 trend_band: np.ndarray = None, cycle_band: np.ndarray = None,
                 seq_len: int = config.SEQUENCE_LENGTH,
                 pred_horizon: int = config.PREDICTION_HORIZON,
                 feature_mean: np.ndarray = None, feature_std: np.ndarray = None,
                 trend_mean: float = None, trend_std: float = None,
                 cycle_mean: float = None, cycle_std: float = None):
        """
        Args:
            features_df: DataFrame with all engineered features (aligned index).
            prices_df: DataFrame with at least 'Close' column.
            regime_labels: Array of regime labels for each row.
            trend_band: CEEMD trend band signal (optional).
            cycle_band: CEEMD cycle band signal (optional).
            seq_len: Lookback window size.
            pred_horizon: Forward prediction horizon in days.
            feature_mean/std: Precomputed normalization stats from train split (prevents leakage).
            trend_mean/std: Precomputed trend band stats from train split.
            cycle_mean/std: Precomputed cycle band stats from train split.
        """
        self.seq_len = seq_len
        self.pred_horizon = pred_horizon

        # Align lengths
        min_len = min(len(features_df), len(prices_df), len(regime_labels))
        features_df = features_df.iloc[:min_len]
        prices_df = prices_df.iloc[:min_len]
        regime_labels = regime_labels[:min_len]

        # Feature matrix
        feature_cols = [c for c in features_df.columns if c not in
                        ['Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close', 'Date']]
        self.features = features_df[feature_cols].values.astype(np.float32)

        # Normalize features (z-score) — fit only on train split when stats are not provided
        if feature_mean is None or feature_std is None:
            self.feature_mean = np.nanmean(self.features, axis=0)
            self.feature_std = np.nanstd(self.features, axis=0) + 1e-8
        else:
            self.feature_mean = np.asarray(feature_mean, dtype=np.float32)
            self.feature_std = np.asarray(feature_std, dtype=np.float32)
        self.features = (self.features - self.feature_mean) / self.feature_std

        # Replace any remaining NaN/inf
        self.features = np.nan_to_num(self.features, nan=0.0, posinf=0.0, neginf=0.0)

        # Close prices for return computation
        self.close_prices = prices_df['Close'].values.astype(np.float32)

        # Regime labels (one-hot)
        self.regime_labels = regime_labels.astype(np.int64)

        # Decomposed bands (if provided, normalize using train stats)
        if trend_band is not None:
            trend_band = trend_band[:min_len].astype(np.float32)
            if trend_mean is None or trend_std is None:
                self.trend_mean = float(np.nanmean(trend_band))
                self.trend_std = float(np.nanstd(trend_band) + 1e-8)
            else:
                self.trend_mean = float(trend_mean)
                self.trend_std = float(trend_std)
            self.trend_band = (trend_band - self.trend_mean) / self.trend_std
        else:
            self.trend_mean = 0.0
            self.trend_std = 1.0
            self.trend_band = None

        if cycle_band is not None:
            cycle_band = cycle_band[:min_len].astype(np.float32)
            if cycle_mean is None or cycle_std is None:
                self.cycle_mean = float(np.nanmean(cycle_band))
                self.cycle_std = float(np.nanstd(cycle_band) + 1e-8)
            else:
                self.cycle_mean = float(cycle_mean)
                self.cycle_std = float(cycle_std)
            self.cycle_band = (cycle_band - self.cycle_mean) / self.cycle_std
        else:
            self.cycle_mean = 0.0
            self.cycle_std = 1.0
            self.cycle_band = None

        # Valid indices (must have enough history and future)
        self.valid_indices = list(range(
            self.seq_len,
            len(self.features) - self.pred_horizon
        ))

        self.feature_names = feature_cols
        self.n_features = len(feature_cols)

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, idx):
        i = self.valid_indices[idx]

        # Feature sequence: (seq_len, n_features)
        x = self.features[i - self.seq_len: i]

        # Regime label for current timestep
        regime = self.regime_labels[i]
        regime_onehot = np.zeros(config.HMM_N_STATES, dtype=np.float32)
        if 0 <= regime < config.HMM_N_STATES:
            regime_onehot[regime] = 1.0

        # Forward return label
        future_price = self.close_prices[i + self.pred_horizon - 1]
        current_price = self.close_prices[i - 1]
        if current_price > 0:
            forward_return = (future_price - current_price) / current_price
        else:
            forward_return = 0.0

        # Classification label: BUY(0), HOLD(1), SELL(2)
        if forward_return > config.SIGNAL_THRESHOLD:
            signal_label = 0  # BUY
        elif forward_return < -config.SIGNAL_THRESHOLD:
            signal_label = 2  # SELL
        else:
            signal_label = 1  # HOLD

        # Trend and cycle sequences (if available)
        if self.trend_band is not None:
            trend_seq = self.trend_band[i - self.seq_len: i].reshape(-1, 1)
        else:
            trend_seq = np.zeros((self.seq_len, 1), dtype=np.float32)

        if self.cycle_band is not None:
            cycle_seq = self.cycle_band[i - self.seq_len: i].reshape(-1, 1)
        else:
            cycle_seq = np.zeros((self.seq_len, 1), dtype=np.float32)

        return {
            'features': torch.tensor(x, dtype=torch.float32),
            'trend': torch.tensor(trend_seq, dtype=torch.float32),
            'cycle': torch.tensor(cycle_seq, dtype=torch.float32),
            'regime': torch.tensor(regime_onehot, dtype=torch.float32),
            'return_label': torch.tensor(forward_return, dtype=torch.float32),
            'signal_label': torch.tensor(signal_label, dtype=torch.long),
        }


# ============================================================================
# MRAFT UNIFIED MODEL
# ============================================================================
class MRAFTModel(nn.Module):
    """
    Multi-Resolution Adaptive Fusion Trader — Unified model combining
    TFT, Mamba, Stockformer, GAT, Cross-Attention Fusion, and Prediction Head.
    """

    def __init__(self, n_features: int, n_stocks: int = 1):
        super().__init__()

        self.n_features = n_features
        self.n_stocks = n_stocks
        
        # Multi-stock embedding
        self.use_multi_stock = n_stocks > 1
        if self.use_multi_stock:
            self.ticker_embedding = nn.Embedding(n_stocks, 8)
            # Add embedding dim to input features
            tft_in_features = n_features + 8
        else:
            tft_in_features = n_features

        # Branch 1: TFT (processes full features)
        self.tft = TemporalFusionTransformer(
            n_features=n_features
        )

        # Branch 2: Mamba (processes cycle band — or full features if no decomp)
        self.mamba = BidirectionalMamba(
            d_model=config.MAMBA_D_MODEL,
            d_state=config.MAMBA_D_STATE,
            d_conv=config.MAMBA_D_CONV,
            expand=config.MAMBA_EXPAND_FACTOR,
            num_layers=config.MAMBA_NUM_LAYERS,
            dropout=config.MAMBA_DROPOUT,
        )
        self.mamba_input_proj = nn.Linear(1, config.MAMBA_D_MODEL)  # project cycle band

        # Branch 3: Stockformer (processes full features)
        self.stockformer = Stockformer(
            in_features=n_features,
            hidden_dim=sum(config.SF_CNN_CHANNELS)
        )

        # Branch 4: GAT (processes per-stock features — simplified for single-stock mode)
        self.gat = StockGAT(
            in_features=n_features
        )

        # Get output dimensions from each branch
        tft_out_dim = config.TFT_HIDDEN_SIZE
        mamba_out_dim = config.MAMBA_D_MODEL
        # Stockformer output dim: sum of CNN channels
        sf_out_dim = sum(config.SF_CNN_CHANNELS)
        gat_out_dim = config.GAT_HIDDEN_DIM

        # Cross-Attention Fusion
        self.fusion = CrossAttentionFusion(
            in_dims={
                'tft': tft_out_dim,
                'mamba': mamba_out_dim,
                'stockformer': sf_out_dim,
                'gat': gat_out_dim,
            },
            hidden_dim=config.FUSION_HIDDEN_DIM,
            num_heads=config.FUSION_NUM_HEADS,
            num_regimes=config.HMM_N_STATES,
            dropout=config.FUSION_DROPOUT,
        )

        # Prediction Head
        self.prediction_head = PredictionHead(
            in_dim=config.FUSION_HIDDEN_DIM,
            num_classes=config.NUM_CLASSES,
        )

    def forward(self, features, trend, cycle, regime, edge_index=None, edge_attr=None):
        """
        Args:
            features: (B, seq_len, n_features) - main feature tensor
            trend: (B, seq_len, 1) - CEEMD trend band
            cycle: (B, seq_len, 1) - CEEMD cycle band
            regime: (B, n_regimes) - one-hot regime label
            edge_index: (2, E) - graph edges (optional, for GAT)
            edge_attr: (E,) - edge weights (optional)
        Returns:
            dict with predictions and interpretability outputs
        """
        batch_size = features.size(0)

        # Branch 1: TFT
        tft_out = self.tft(features)
        tft_repr = tft_out['predictions']  # (B, pred_horizon)
        # Pool TFT predictions to get a representation
        tft_repr_pooled = nn.functional.adaptive_avg_pool1d(
            tft_repr.unsqueeze(1), config.TFT_HIDDEN_SIZE
        ).squeeze(1)  # (B, TFT_HIDDEN_SIZE)

        # Branch 2: Mamba (on cycle band)
        mamba_input = self.mamba_input_proj(cycle)  # (B, seq_len, d_model)
        mamba_out = self.mamba(mamba_input)  # (B, seq_len, d_model)
        mamba_repr = mamba_out.mean(dim=1)  # (B, d_model) - global average pool

        # Branch 3: Stockformer
        sf_repr = self.stockformer(features)  # (B, sf_out_dim)

        # Branch 4: GAT — use last timestep features as node features
        # For single stock, create dummy self-loop graph
        last_features = features[:, -1, :]  # (B, n_features)
        if edge_index is None:
            # Single stock mode: self-loop
            edge_index = torch.tensor([[0], [0]], dtype=torch.long, device=features.device)
            edge_attr = torch.ones(1, device=features.device)

        # GAT expects (num_nodes, feature_dim) — process each sample
        # For simplicity, use batch-wise processing with dummy graph
        gat_repr = self.gat(last_features, edge_index, edge_attr)  # (B, gat_out_dim)

        # Cross-Attention Fusion
        branch_outputs = {
            'tft': tft_repr_pooled,
            'mamba': mamba_repr,
            'stockformer': sf_repr,
            'gat': gat_repr,
        }
        fused, fusion_weights = self.fusion(branch_outputs, regime)
        # fused: (B, FUSION_HIDDEN_DIM), fusion_weights: (B, 4)

        # Prediction Head
        pred_out = self.prediction_head(fused)

        return {
            'signal': pred_out['signal'],             # (B, 3) raw class logits
            'signal_probs': pred_out.get('signal_probs', torch.softmax(pred_out['signal'], dim=-1)),
            'predicted_return': pred_out['predicted_return'],  # (B, 1)
            'confidence': pred_out['confidence'],     # (B, 1)
            'fusion_weights': fusion_weights,         # (B, 4)
            'attention_weights': tft_out.get('attention_weights', None),
            'feature_importance': tft_out.get('feature_importance', None),
        }


# ============================================================================
# TRAINING LOOP
# ============================================================================
class MRAFTTrainer:
    """Handles training with early stopping, LR scheduling, and checkpointing."""

    def __init__(self, model: MRAFTModel, device=config.DEVICE):
        self.model = model.to(device)
        self.device = device

        # Loss functions
        self.stocktan_loss = StockTanLoss(
            alpha=config.STOCKTAN_ALPHA,
            lam=config.STOCKTAN_LAMBDA,
        )
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=0.05)

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY,
        )

        # LR scheduler — reduce smoothly on validation plateau (avoids restart spikes)
        self.scheduler = ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6
        )

        # Training state
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.training_history = {'train_loss': [], 'val_loss': [], 'lr': []}

    def train_epoch(self, train_loader: DataLoader) -> float:
        """Train for one epoch. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for batch in tqdm(train_loader, desc="Training", leave=False):
            features = batch['features'].to(self.device)
            trend = batch['trend'].to(self.device)
            cycle = batch['cycle'].to(self.device)
            regime = batch['regime'].to(self.device)
            return_label = batch['return_label'].to(self.device)
            signal_label = batch['signal_label'].to(self.device)

            # Forward pass
            outputs = self.model(features, trend, cycle, regime)

            # Combined loss
            reg_loss = self.stocktan_loss(
                outputs['predicted_return'].squeeze(-1), return_label
            )
            cls_loss = self.ce_loss(outputs['signal'], signal_label)
            loss = 0.6 * reg_loss + 0.4 * cls_loss

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        return total_loss / max(n_batches, 1)

    @torch.no_grad()
    def validate(self, val_loader: DataLoader) -> dict:
        """Validate and return metrics."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        all_pred_returns = []
        all_true_returns = []
        n_batches = 0

        for batch in tqdm(val_loader, desc="Validating", leave=False):
            features = batch['features'].to(self.device)
            trend = batch['trend'].to(self.device)
            cycle = batch['cycle'].to(self.device)
            regime = batch['regime'].to(self.device)
            return_label = batch['return_label'].to(self.device)
            signal_label = batch['signal_label'].to(self.device)

            outputs = self.model(features, trend, cycle, regime)

            pred_return = outputs['predicted_return'].squeeze(-1)
            reg_loss = self.stocktan_loss(pred_return, return_label)
            cls_loss = self.ce_loss(outputs['signal'], signal_label)
            loss = 0.6 * reg_loss + 0.4 * cls_loss

            total_loss += loss.item()
            n_batches += 1

            preds = torch.argmax(outputs['signal'], dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(signal_label.cpu().numpy())
            all_pred_returns.extend(pred_return.cpu().numpy())
            all_true_returns.extend(return_label.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_pred_returns = np.array(all_pred_returns)
        all_true_returns = np.array(all_true_returns)
        accuracy = float(np.mean(all_preds == all_labels))
        direction_accuracy = float(np.mean(np.sign(all_pred_returns) == np.sign(all_true_returns)))

        return {
            'val_loss': total_loss / max(n_batches, 1),
            'accuracy': accuracy,
            'direction_accuracy': direction_accuracy,
        }

    def train(self, train_loader, val_loader, num_epochs=config.NUM_EPOCHS):
        """Full training loop with early stopping."""
        logger.info(f"Training on {self.device} for up to {num_epochs} epochs")
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        try:
            mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
            mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)
            mlflow.start_run()
            mlflow.log_params({
                "num_epochs": num_epochs,
                "batch_size": config.BATCH_SIZE,
                "learning_rate": config.LEARNING_RATE,
                "weight_decay": config.WEIGHT_DECAY,
                "seq_len": config.SEQUENCE_LENGTH
            })
        except Exception:
            pass

        for epoch in range(1, num_epochs + 1):
            start_time = time.time()

            # Train
            train_loss = self.train_epoch(train_loader)

            # Validate
            val_metrics = self.validate(val_loader)
            val_loss = val_metrics['val_loss']

            # Step ReduceLROnPlateau based on validation loss
            self.scheduler.step(val_loss)

            elapsed = time.time() - start_time
            lr = self.optimizer.param_groups[0]['lr']

            try:
                mlflow.log_metrics({
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "accuracy": val_metrics['accuracy']
                }, step=epoch)
            except Exception:
                pass

            # Log
            logger.info(
                f"Epoch {epoch}/{num_epochs} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"Accuracy: {val_metrics['accuracy']:.4f} | "
                f"LR: {lr:.2e} | "
                f"Time: {elapsed:.1f}s"
            )

            self.training_history['train_loss'].append(train_loss)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['lr'].append(lr)

            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint(os.path.join(config.MODEL_DIR, 'best_model.pt'))
                logger.info(f"  ✓ New best model saved (val_loss={val_loss:.6f})")
            else:
                self.patience_counter += 1
                if self.patience_counter >= config.EARLY_STOPPING_PATIENCE:
                    logger.info(f"  ✗ Early stopping at epoch {epoch}")
                    break

        # Save final model
        self.save_checkpoint(os.path.join(config.MODEL_DIR, 'final_model.pt'))

        # Save training history
        with open(os.path.join(config.RESULTS_DIR, 'training_history.json'), 'w') as f:
            json.dump(self.training_history, f, indent=2)

        logger.info("Training complete!")

        try:
            mlflow.pytorch.log_model(self.model, "best_model")
            mlflow.end_run()
        except Exception:
            pass

        return self.training_history

    def save_checkpoint(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'training_history': self.training_history,
        }, path)

    def load_checkpoint(self, path: str):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.training_history = checkpoint.get('training_history', self.training_history)
        logger.info(f"Loaded checkpoint from {path}")


# ============================================================================
# DATA PREPARATION PIPELINE
# ============================================================================
def prepare_data(ticker: str = None):
    """
    Full data preparation: fetch → features → decompose → regime detect → dataset.

    Returns train/val/test DataLoaders and metadata.
    """
    logger.info("=" * 60)
    logger.info("MRAFT DATA PREPARATION PIPELINE")
    logger.info("=" * 60)

    # 1. Fetch data
    logger.info("[1/5] Fetching market data...")
    pipeline = DataPipeline()
    pipeline._override_tickers = [ticker] if ticker else None
    pipeline.fetch_data()
    pipeline.preprocess()
    data_dict = pipeline.get_dataframes()
    splits = pipeline.split_data()

    # Use first ticker if not specified
    if ticker is None:
        ticker = config.STOCK_TICKERS[0]

    if ticker not in data_dict:
        error_msg = f"Ticker {ticker} not found. Available: {list(data_dict.keys())}"
        logger.error(error_msg)
        raise ValueError(error_msg)

    df = data_dict[ticker].copy()
    logger.info(f"  Using ticker: {ticker}, {len(df)} rows")

    # 2. Feature engineering
    logger.info("[2/5] Computing technical indicators...")
    fe = FeatureEngineer()
    df_features = fe.compute_all_features(df)
    feature_names = fe.get_feature_names()
    logger.info(f"  Computed {len(feature_names)} features")

    # 3. Time-based split BEFORE fitting CEEMD/HMM/scalers (prevents data leakage)
    n = len(df_features)
    train_end = int(n * config.TRAIN_RATIO)
    val_end = int(n * (config.TRAIN_RATIO + config.VAL_RATIO))

    train_df = df_features.iloc[:train_end].copy()
    val_df = df_features.iloc[train_end:val_end].copy()
    test_df = df_features.iloc[val_end:].copy()

    # 4. CEEMD Decomposition (per split so future prices never leak into earlier IMFs)
    logger.info("[3/5] Decomposing price signal (CEEMDAN) per split...")
    decomposer = CEEMDDecomposer()

    def _decompose_split(split_df, name):
        try:
            decomp = decomposer.decompose(split_df['Close'].values)
            logger.info(f"  {name}: decomposed into {len(decomp.get('imfs', []))} IMFs")
            return decomp.get('trend_band', None), decomp.get('cycle_band', None)
        except Exception as e:
            logger.warning(f"  {name}: CEEMD failed ({e}), using zeros")
            return None, None

    train_trend, train_cycle = _decompose_split(train_df, "Train")
    val_trend, val_cycle = _decompose_split(val_df, "Val")
    test_trend, test_cycle = _decompose_split(test_df, "Test")

    # 5. Regime detection (fit HMM on TRAIN split only, then predict each split)
    logger.info("[4/5] Detecting market regimes (HMM, fit on train only)...")
    regime_detector = RegimeDetector()
    try:
        regime_detector.fit(train_df[['Close', 'Volume']].copy())
        train_regimes = regime_detector.predict(train_df[['Close', 'Volume']].copy())
        val_regimes = regime_detector.predict(val_df[['Close', 'Volume']].copy())
        test_regimes = regime_detector.predict(test_df[['Close', 'Volume']].copy())
        unique_regimes = np.unique(train_regimes)
        logger.info(f"  Detected {len(unique_regimes)} regimes on train: {unique_regimes}")
    except Exception as e:
        logger.warning(f"  Regime detection failed ({e}), using zeros")
        train_regimes = np.zeros(len(train_df), dtype=np.int64)
        val_regimes = np.zeros(len(val_df), dtype=np.int64)
        test_regimes = np.zeros(len(test_df), dtype=np.int64)

    regime_labels = np.concatenate([train_regimes, val_regimes, test_regimes])

    # 6. Create datasets (fit scalers on TRAIN split only, apply to val/test)
    logger.info("[5/5] Creating datasets...")

    train_dataset = MRAFTDataset(
        features_df=train_df,
        prices_df=train_df,
        regime_labels=train_regimes,
        trend_band=train_trend,
        cycle_band=train_cycle,
    )
    val_dataset = MRAFTDataset(
        features_df=val_df,
        prices_df=val_df,
        regime_labels=val_regimes,
        trend_band=val_trend,
        cycle_band=val_cycle,
        feature_mean=train_dataset.feature_mean,
        feature_std=train_dataset.feature_std,
        trend_mean=train_dataset.trend_mean,
        trend_std=train_dataset.trend_std,
        cycle_mean=train_dataset.cycle_mean,
        cycle_std=train_dataset.cycle_std,
    )
    test_dataset = MRAFTDataset(
        features_df=test_df,
        prices_df=test_df,
        regime_labels=test_regimes,
        trend_band=test_trend,
        cycle_band=test_cycle,
        feature_mean=train_dataset.feature_mean,
        feature_std=train_dataset.feature_std,
        trend_mean=train_dataset.trend_mean,
        trend_std=train_dataset.trend_std,
        cycle_mean=train_dataset.cycle_mean,
        cycle_std=train_dataset.cycle_std,
    )

    # Persist preprocessing stats for inference consistency
    preprocessor_path = os.path.join(config.MODEL_DIR, 'preprocessor.json')
    try:
        with open(preprocessor_path, 'w') as f:
            json.dump({
                'ticker': ticker,
                'n_features': train_dataset.n_features,
                'feature_names': train_dataset.feature_names,
                'feature_mean': [float(x) for x in train_dataset.feature_mean],
                'feature_std': [float(x) for x in train_dataset.feature_std],
                'trend_mean': float(train_dataset.trend_mean),
                'trend_std': float(train_dataset.trend_std),
                'cycle_mean': float(train_dataset.cycle_mean),
                'cycle_std': float(train_dataset.cycle_std),
                'regime_state_map': {str(k): v for k, v in regime_detector.state_map.items()},
            }, f, indent=2)
        logger.info(f"  Saved preprocessor stats to {preprocessor_path}")
    except Exception as e:
        logger.warning(f"  Failed to save preprocessor stats: {e}")

    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE,
        shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True,
    )

    logger.info(f"  Train: {len(train_dataset)} samples")
    logger.info(f"  Val: {len(val_dataset)} samples")
    logger.info(f"  Test: {len(test_dataset)} samples")

    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'n_features': train_dataset.n_features,
        'feature_names': train_dataset.feature_names,
        'feature_mean': train_dataset.feature_mean,
        'feature_std': train_dataset.feature_std,
        'ticker': ticker,
        'df_features': df_features,
        'regime_labels': regime_labels,
        'prices_df': df_features[['Close']],
    }


def prepare_multi_stock_data(tickers=None):
    """
    Pool train/val/test datasets across multiple stocks (10x more training data).
    Each stock is split chronologically with CEEMD/HMM/scalers fit on TRAIN only.
    """
    if tickers is None:
        tickers = list(config.STOCK_TICKERS)

    logger.info("=" * 60)
    logger.info(f"MRAFT MULTI-STOCK DATA PREPARATION ({len(tickers)} tickers)")
    logger.info("=" * 60)

    train_datasets, val_datasets, test_datasets = [], [], []
    last_meta = None

    for t in tickers:
        try:
            d = prepare_data(ticker=t)
            train_datasets.append(d['train_loader'].dataset)
            val_datasets.append(d['val_loader'].dataset)
            test_datasets.append(d['test_loader'].dataset)
            last_meta = d
        except Exception as e:
            logger.warning(f"  Skipping {t}: {e}")

    if not train_datasets:
        raise ValueError("No valid stock datasets could be prepared.")

    train_ds = ConcatDataset(train_datasets)
    val_ds = ConcatDataset(val_datasets)
    test_ds = ConcatDataset(test_datasets)

    train_loader = DataLoader(
        train_ds, batch_size=config.BATCH_SIZE,
        shuffle=True, num_workers=config.NUM_WORKERS, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=config.BATCH_SIZE,
        shuffle=False, num_workers=config.NUM_WORKERS, pin_memory=True,
    )

    logger.info(
        f"Multi-stock totals | Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}"
    )

    return {
        'train_loader': train_loader,
        'val_loader': val_loader,
        'test_loader': test_loader,
        'n_features': last_meta['n_features'],
        'feature_names': last_meta['feature_names'],
        'feature_mean': last_meta['feature_mean'],
        'feature_std': last_meta['feature_std'],
        'ticker': 'MULTI_STOCK',
        'tickers': tickers,
        'df_features': last_meta['df_features'],
        'regime_labels': last_meta['regime_labels'],
        'prices_df': last_meta['prices_df'],
    }


# ============================================================================
# MAIN
# ============================================================================
def main(multi_stock: bool = False):
    """Run full training pipeline."""
    # Set seeds
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.SEED)

    logger.info(f"Device: {config.DEVICE}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Prepare data
    data = prepare_multi_stock_data() if multi_stock else prepare_data()

    # Initialize model
    model = MRAFTModel(n_features=data['n_features'])
    logger.info(f"Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters")

    # Train
    trainer = MRAFTTrainer(model)
    history = trainer.train(data['train_loader'], data['val_loader'])

    # Final evaluation on test set
    logger.info("\n" + "=" * 60)
    logger.info("FINAL TEST EVALUATION")
    logger.info("=" * 60)

    trainer.load_checkpoint(os.path.join(config.MODEL_DIR, 'best_model.pt'))
    test_metrics = trainer.validate(data['test_loader'])

    logger.info(f"Test Loss: {test_metrics['val_loss']:.6f}")
    logger.info(f"Test Accuracy: {test_metrics['accuracy']:.4f}")

    # Save test metrics
    with open(os.path.join(config.RESULTS_DIR, 'test_metrics.json'), 'w') as f:
        json.dump(test_metrics, f, indent=2)

    logger.info(f"\nResults saved to {config.RESULTS_DIR}")
    return model, data, test_metrics


if __name__ == '__main__':
    main()
