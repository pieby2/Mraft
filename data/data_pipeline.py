import os
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
import config

class DataPipeline:
    """
    DataPipeline handles fetching, preprocessing, and splitting multi-stock OHLCV data.
    """
    def __init__(self):
        self.tickers = config.STOCK_TICKERS
        self.benchmark_ticker = config.BENCHMARK_TICKER
        self.start_date = config.DATA_START_DATE
        self.end_date = config.DATA_END_DATE
        self.data_dir = config.DATA_DIR
        self.raw_data: Dict[str, pd.DataFrame] = {}
        self.processed_data: Dict[str, pd.DataFrame] = {}
        
        # Split configurations
        self.train_ratio = config.TRAIN_RATIO
        self.val_ratio = config.VAL_RATIO
        self.test_ratio = config.TEST_RATIO
        
    def fetch_data(self, force_download: bool = False) -> None:
        """
        Fetches stock data from yfinance and caches it locally.
        Also fetches the benchmark data.
        """
        all_tickers = getattr(self, "_override_tickers", self.tickers + [self.benchmark_ticker])
        if all_tickers is None: all_tickers = self.tickers + [self.benchmark_ticker]
        for ticker in all_tickers:
            cache_file = os.path.join(self.data_dir, f"{ticker}_raw.csv")
            if not force_download and os.path.exists(cache_file):
                print(f"Loading {ticker} from cache: {cache_file}")
                df = pd.read_csv(cache_file, index_col='Date', parse_dates=True)
            else:
                import yfinance as yf
                print(f"Downloading {ticker} from yfinance...")
                df = yf.download(ticker, start=self.start_date, end=self.end_date)
                
                # MultiIndex columns might be returned by yfinance latest versions, let's flatten if so
                if isinstance(df.columns, pd.MultiIndex):
                    # Usually levels are (Feature, Ticker)
                    # We just take the Feature level
                    df.columns = df.columns.get_level_values(0)
                    
                if df.empty:
                    print(f"Warning: No data downloaded for {ticker}")
                    continue
                df.to_csv(cache_file)
            self.raw_data[ticker] = df
            
    def preprocess(self) -> None:
        """
        Preprocesses the raw data: handles missing values by forward-filling, 
        then drops remaining NaNs.
        """
        if not self.raw_data:
            print("No raw data found. Please run fetch_data() first.")
            return

        for ticker, df in self.raw_data.items():
            print(f"Preprocessing {ticker}...")
            # Ensure index is datetime
            df.index = pd.to_datetime(df.index)
            # Sort by date just in case
            df = df.sort_index()
            
            # Forward fill missing values
            df = df.ffill()
            
            # Drop any remaining NaNs (usually at the beginning)
            df = df.dropna()
            
            # Keep standard OHLCV columns (ensure consistent naming)
            expected_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            # Also keep 'Adj Close' if available
            if 'Adj Close' in df.columns:
                expected_cols.append('Adj Close')
            
            # Subset to expected columns that exist
            cols_to_keep = [c for c in expected_cols if c in df.columns]
            df = df[cols_to_keep]
            
            self.processed_data[ticker] = df
            
    def split_data(self) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
        """
        Creates temporal train/val/test splits (time-ordered, no shuffle).
        
        Returns:
            Dict mapping ticker to (train_df, val_df, test_df)
        """
        splits = {}
        for ticker, df in self.processed_data.items():
            n = len(df)
            train_end = int(n * self.train_ratio)
            val_end = train_end + int(n * self.val_ratio)
            
            train_df = df.iloc[:train_end].copy()
            val_df = df.iloc[train_end:val_end].copy()
            test_df = df.iloc[val_end:].copy()
            
            splits[ticker] = (train_df, val_df, test_df)
            print(f"Split {ticker} into Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
            
        return splits
        
    def get_dataframes(self) -> Dict[str, pd.DataFrame]:
        """
        Returns the processed dataframes keyed by ticker.
        """
        if not self.processed_data:
            print("Processed data is empty. Did you run preprocess()?")
        return self.processed_data
