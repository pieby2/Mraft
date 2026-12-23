import json
import logging
import os
from typing import Dict, Any, Optional

import numpy as np
import pandas as pd
import torch

import config
from data.feature_engineering import FeatureEngineer
from train import MRAFTModel

logger = logging.getLogger(__name__)

SIGNAL_MAP = {0: "BUY", 1: "HOLD", 2: "SELL"}
BRANCH_NAMES = ("TFT", "Mamba", "Stockformer", "GAT")


class InferencePipeline:
    """Runs real MRAFT model inference using saved checkpoints and scalers."""

    def __init__(self):
        self.device = config.DEVICE
        self.model: Optional[MRAFTModel] = None
        self.n_features: Optional[int] = None
        self.preprocessor: Optional[Dict[str, Any]] = None
        self.feature_engineer = FeatureEngineer()
        self.data_cache: Dict[str, pd.DataFrame] = {}

    @staticmethod
    def _infer_n_features_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> int:
        """Infer n_features directly from TFT feature_proj keys in a checkpoint."""
        indices = []
        for key in state_dict.keys():
            if key.startswith("tft.feature_proj.") and key.endswith(".weight"):
                parts = key.split(".")
                if len(parts) >= 4 and parts[2].isdigit():
                    indices.append(int(parts[2]))
        if indices:
            return max(indices) + 1
        # Fallback: inspect stockformer or gat first layer if present
        for key, tensor in state_dict.items():
            if "gat" in key and "lin" in key and key.endswith(".weight") and tensor.ndim == 2:
                return int(tensor.shape[1])
        raise ValueError("Unable to infer n_features from model checkpoint state_dict.")

    @staticmethod
    def _infer_arch_from_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, int]:
        """Infer model dimensions directly from a checkpoint state_dict."""
        arch: Dict[str, int] = {}
        if "tft.feature_proj.0.weight" in state_dict:
            arch["TFT_HIDDEN_SIZE"] = int(state_dict["tft.feature_proj.0.weight"].shape[0])
        if "mamba_input_proj.weight" in state_dict:
            arch["MAMBA_D_MODEL"] = int(state_dict["mamba_input_proj.weight"].shape[0])
        layer_indices = []
        for k in state_dict.keys():
            if k.startswith("mamba.forward_layers."):
                parts = k.split(".")
                if len(parts) >= 3 and parts[2].isdigit():
                    layer_indices.append(int(parts[2]))
        if layer_indices:
            arch["MAMBA_NUM_LAYERS"] = max(layer_indices) + 1
        if "fusion.norm.weight" in state_dict:
            arch["FUSION_HIDDEN_DIM"] = int(state_dict["fusion.norm.weight"].shape[0])
        return arch

    def _load_preprocessor(self) -> Optional[Dict[str, Any]]:
        preprocessor_path = os.path.join(config.MODEL_DIR, "preprocessor.json")
        if os.path.exists(preprocessor_path):
            try:
                with open(preprocessor_path, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load preprocessor.json: {e}")
        return None

    def load_model(self):
        """Load the trained MRAFT model and optional preprocessor stats from disk."""
        model_path = os.path.join(config.MODEL_DIR, "best_model.pt")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found at {model_path}")

        self.preprocessor = self._load_preprocessor()
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        state_dict = checkpoint["model_state_dict"]

        self.n_features = self._infer_n_features_from_state_dict(state_dict)
        if self.preprocessor and self.preprocessor.get("n_features") != self.n_features:
            logger.warning(
                f"preprocessor.json n_features ({self.preprocessor.get('n_features')}) "
                f"does not match checkpoint ({self.n_features}); falling back to window normalization."
            )
            self.preprocessor = None

        # Match model architecture to checkpoint weights (works across old & new configs)
        arch_overrides = self._infer_arch_from_state_dict(state_dict)
        saved_config = {}
        for attr, value in arch_overrides.items():
            saved_config[attr] = getattr(config, attr)
            setattr(config, attr, value)
        try:
            self.model = MRAFTModel(n_features=self.n_features).to(self.device)
        finally:
            for attr, value in saved_config.items():
                setattr(config, attr, value)

        self.model.load_state_dict(state_dict)
        self.model.eval()
        logger.info(
            f"Model loaded successfully from {model_path} "
            f"(n_features={self.n_features}, arch={arch_overrides})."
        )

    def _load_market_data(self, ticker: str) -> pd.DataFrame:
        """Load OHLCV data from local cache first, falling back to yfinance."""
        ticker_upper = ticker.upper()
        if ticker_upper in self.data_cache:
            return self.data_cache[ticker_upper]

        cache_file = os.path.join(config.DATA_DIR, f"{ticker_upper}_raw.csv")
        df = None

        if os.path.exists(cache_file):
            df = pd.read_csv(cache_file, index_col="Date", parse_dates=True)
        else:
            import yfinance as yf

            df = yf.download(ticker_upper, period="2y", progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

        if df is None or df.empty:
            raise ValueError(
                f"No market data available for {ticker_upper} (not in saved_data/ and yfinance returned empty)."
            )

        df.index = pd.to_datetime(df.index)
        df = df.sort_index().ffill().dropna()
        expected_cols = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[expected_cols]
        self.data_cache[ticker_upper] = df
        return df

    def _build_inputs(self, df: pd.DataFrame, date: Optional[str] = None):
        """Build normalized model input tensors for the most recent sequence window."""
        if date:
            try:
                cutoff = pd.to_datetime(date)
                sliced = df.loc[:cutoff]
                if len(sliced) >= config.SEQUENCE_LENGTH + 30:
                    df = sliced
            except Exception:
                pass

        df_features = self.feature_engineer.compute_all_features(df.copy())
        if len(df_features) < config.SEQUENCE_LENGTH:
            raise ValueError(
                f"Insufficient rows after feature engineering ({len(df_features)} < {config.SEQUENCE_LENGTH})."
            )

        exclude_cols = {"Open", "High", "Low", "Close", "Volume", "Adj Close", "Date"}
        if self.preprocessor and self.preprocessor.get("feature_names"):
            feature_cols = self.preprocessor["feature_names"]
            # Ensure all expected columns exist
            for col in feature_cols:
                if col not in df_features.columns:
                    df_features[col] = 0.0
            feat_matrix = df_features[feature_cols].values.astype(np.float32)
            mean = np.asarray(self.preprocessor["feature_mean"], dtype=np.float32)
            std = np.asarray(self.preprocessor["feature_std"], dtype=np.float32) + 1e-8
            feat_matrix = (feat_matrix - mean) / std
        else:
            feature_cols = [c for c in df_features.columns if c not in exclude_cols]
            feat_matrix = df_features[feature_cols].values.astype(np.float32)
            # Align feature dimension strictly to the loaded checkpoint
            if feat_matrix.shape[1] > self.n_features:
                feat_matrix = feat_matrix[:, : self.n_features]
            elif feat_matrix.shape[1] < self.n_features:
                pad = np.zeros((feat_matrix.shape[0], self.n_features - feat_matrix.shape[1]), dtype=np.float32)
                feat_matrix = np.concatenate([feat_matrix, pad], axis=1)
            # Causal normalization using trailing available history (no future data)
            mean = np.nanmean(feat_matrix, axis=0)
            std = np.nanstd(feat_matrix, axis=0) + 1e-8
            feat_matrix = (feat_matrix - mean) / std

        feat_matrix = np.nan_to_num(feat_matrix, nan=0.0, posinf=0.0, neginf=0.0)
        seq_features = feat_matrix[-config.SEQUENCE_LENGTH :]

        # Trend & cycle bands (defaults to zeros if decomposition is unavailable)
        close_window = df_features["Close"].values[-config.SEQUENCE_LENGTH :].astype(np.float32)
        trend_seq = np.zeros((config.SEQUENCE_LENGTH, 1), dtype=np.float32)
        cycle_seq = np.zeros((config.SEQUENCE_LENGTH, 1), dtype=np.float32)
        try:
            from decomposition.ceemd_decomposer import CEEMDDecomposer

            decomposer = CEEMDDecomposer()
            decomp = decomposer.decompose(df_features["Close"].values[-252:])
            t_band = decomp.get("trend_band")
            c_band = decomp.get("cycle_band")
            if t_band is not None and len(t_band) >= config.SEQUENCE_LENGTH:
                t_slice = t_band[-config.SEQUENCE_LENGTH :].astype(np.float32)
                t_mean = float(self.preprocessor["trend_mean"]) if self.preprocessor else float(np.nanmean(t_slice))
                t_std = (float(self.preprocessor["trend_std"]) if self.preprocessor else float(np.nanstd(t_slice))) + 1e-8
                trend_seq = ((t_slice - t_mean) / t_std).reshape(-1, 1)
            if c_band is not None and len(c_band) >= config.SEQUENCE_LENGTH:
                c_slice = c_band[-config.SEQUENCE_LENGTH :].astype(np.float32)
                c_mean = float(self.preprocessor["cycle_mean"]) if self.preprocessor else float(np.nanmean(c_slice))
                c_std = (float(self.preprocessor["cycle_std"]) if self.preprocessor else float(np.nanstd(c_slice))) + 1e-8
                cycle_seq = ((c_slice - c_mean) / c_std).reshape(-1, 1)
        except Exception as e:
            logger.debug(f"CEEMD skipped during inference: {e}")

        # Regime detection on available history (fallback to uniform neutral state 0)
        regime_idx = 0
        regime_name = "Unknown"
        try:
            from decomposition.regime_detector import RegimeDetector

            detector = RegimeDetector()
            hist = df_features[["Close", "Volume"]].iloc[-504:].copy()
            detector.fit(hist)
            labels = detector.predict(hist)
            if len(labels) > 0 and 0 <= int(labels[-1]) < config.HMM_N_STATES:
                regime_idx = int(labels[-1])
                regime_name = detector.get_regime_name(regime_idx)
        except Exception as e:
            logger.debug(f"HMM regime detection skipped during inference: {e}")

        regime_onehot = np.zeros(config.HMM_N_STATES, dtype=np.float32)
        regime_onehot[regime_idx] = 1.0

        current_price = float(close_window[-1])
        effective_date = str(df_features.index[-1].date()) if hasattr(df_features.index[-1], "date") else str(date or "today")

        tensors = {
            "features": torch.tensor(seq_features, dtype=torch.float32, device=self.device).unsqueeze(0),
            "trend": torch.tensor(trend_seq, dtype=torch.float32, device=self.device).unsqueeze(0),
            "cycle": torch.tensor(cycle_seq, dtype=torch.float32, device=self.device).unsqueeze(0),
            "regime": torch.tensor(regime_onehot, dtype=torch.float32, device=self.device).unsqueeze(0),
        }
        return tensors, current_price, effective_date, regime_name

    @torch.no_grad()
    def predict(self, ticker: str, date: str = None) -> Dict[str, Any]:
        """Run a real forward pass through MRAFTModel and return formatted predictions."""
        if self.model is None:
            self.load_model()

        df = self._load_market_data(ticker)
        tensors, current_price, effective_date, regime_name = self._build_inputs(df, date=date)

        outputs = self.model(
            tensors["features"],
            tensors["trend"],
            tensors["cycle"],
            tensors["regime"],
        )

        # Support both logits ('signal') and probabilities ('signal_probs')
        signal_probs = outputs.get("signal_probs")
        if signal_probs is None:
            signal_probs = torch.softmax(outputs["signal"], dim=-1)

        probs_np = signal_probs.squeeze(0).cpu().numpy()
        pred_class = int(np.argmax(probs_np))
        signal = SIGNAL_MAP.get(pred_class, "HOLD")
        confidence = float(probs_np[pred_class])
        predicted_return = float(outputs["predicted_return"].squeeze().cpu().item())

        fw_np = outputs["fusion_weights"].squeeze(0).cpu().numpy()
        fusion_weights = {
            name: round(float(fw_np[i]), 4)
            for i, name in enumerate(BRANCH_NAMES)
            if i < len(fw_np)
        }

        horizon_days = max(1, config.PREDICTION_HORIZON)
        daily_return = predicted_return / horizon_days
        predicted_price_1d = round(current_price * (1.0 + daily_return), 2)
        predicted_price_7d = round(current_price * (1.0 + predicted_return * (7.0 / horizon_days)), 2)

        # Conservative half-Kelly sizing derived from class probability edge
        kelly_fraction = round(float(max(0.0, min(0.25, (confidence - 0.5) * 0.5))), 4)

        return {
            "ticker": ticker.upper(),
            "date": date if date else effective_date,
            "signal": signal,
            "confidence": round(confidence, 4),
            "predicted_return": round(predicted_return, 6),
            "fusion_weights": fusion_weights,
            "ensemble_agreement": round(confidence, 4),
            "kelly_fraction": kelly_fraction,
            "current_price": round(current_price, 2),
            "predicted_price_1d": predicted_price_1d,
            "predicted_price_7d": predicted_price_7d,
            "regime": regime_name,
        }


inference_pipeline = InferencePipeline()
