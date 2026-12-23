import os
from prefect import task, flow
import pandas as pd
from typing import Dict, List, Any

import config
from data.live_data import LiveDataFetcher
from data.feature_engineering import FeatureEngineer
from monitoring.drift_detector import DriftDetector
from monitoring.alerting import TelegramAlertBot
from api.inference import inference_pipeline

@task(retries=2, retry_delay_seconds=60)
def fetch_market_data(ticker: str) -> pd.DataFrame:
    """Fetches the latest OHLCV data."""
    fetcher = LiveDataFetcher()
    return fetcher.fetch_latest(ticker, lookback_days=120)

@task
def compute_features(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Computes technical, sentiment, and options features."""
    fe = FeatureEngineer()
    return fe.create_features(df, add_live_features=True, ticker=ticker)

@task
def check_data_drift(current_features: pd.DataFrame, ticker: str) -> bool:
    """Checks for data drift against the training distribution."""
    # In a real setup, we load the historical reference data from the Feature Store
    # For now, we mock it
    reference_data = current_features.copy() # Placeholder
    
    detector = DriftDetector()
    is_drifted, report_path = detector.check_data_drift(reference_data, current_features)
    
    if is_drifted:
        bot = TelegramAlertBot()
        bot.send_drift_alert(report_path)
        
    return is_drifted

@task
def generate_prediction(ticker: str) -> Dict[str, Any]:
    """Runs inference using the deployed model."""
    # We rely on the unified inference pipeline
    # Ensure model is loaded
    if inference_pipeline.model is None:
        inference_pipeline.load_model()
        
    # We predict for 'today' (inference_pipeline internally fetches data, 
    # but in a pure prefect flow, we'd pass the computed features directly to the model).
    # Using the pipeline for simplicity here:
    return inference_pipeline.predict(ticker)

@task
def send_alerts(prediction: Dict[str, Any]):
    """Sends the daily signal via Telegram."""
    bot = TelegramAlertBot()
    bot.send_daily_signals(prediction)

@flow(name="MRAFT Daily Trading Pipeline")
def daily_pipeline():
    """
    Orchestrates the daily end-to-end flow for all configured tickers.
    """
    for ticker in config.STOCK_TICKERS:
        print(f"--- Processing {ticker} ---")
        
        # 1. Fetch Data
        raw_data = fetch_market_data(ticker)
        
        # 2. Compute Features
        features = compute_features(raw_data, ticker)
        
        # 3. Drift Check
        is_drifted = check_data_drift(features, ticker)
        
        # 4. Predict
        prediction = generate_prediction(ticker)
        prediction['ticker'] = ticker
        
        # 5. Alert
        send_alerts(prediction)
        
if __name__ == "__main__":
    # Can be triggered manually or run via prefect agent
    daily_pipeline()
