import yfinance as yf
import pandas as pd
import datetime
from typing import Optional
import config

class LiveDataFetcher:
    """
    Fetches real-time market data for the MRAFT pipeline.
    """
    def __init__(self):
        self.tickers = config.STOCK_TICKERS
        
    def fetch_latest(self, ticker: str, lookback_days: int = 90) -> pd.DataFrame:
        """
        Fetches the most recent OHLCV data up to today.
        """
        end_date = datetime.date.today()
        # Add 1 day to end_date to ensure we get today's data if available
        end_date_str = (end_date + datetime.timedelta(days=1)).strftime("%Y-%m-%d")
        start_date_str = (end_date - datetime.timedelta(days=lookback_days)).strftime("%Y-%m-%d")
        
        df = yf.download(ticker, start=start_date_str, end=end_date_str)
        
        # Flatten MultiIndex if necessary (yfinance behavior)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        if df.empty:
            print(f"Warning: No recent data found for {ticker}")
            
        # Ensure we don't return future dates if timezone logic goes weird
        df = df[df.index.date <= end_date]
        return df
        
    def stream_intraday(self, ticker: str, interval: str = '1h', days: int = 7) -> pd.DataFrame:
        """
        Fetches intraday data for multi-timeframe feature generation.
        interval can be '1m', '5m', '15m', '30m', '1h'
        """
        df = yf.download(ticker, period=f"{days}d", interval=interval)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
        
    def is_market_open(self) -> bool:
        """
        Checks if the Indian Stock Market (NSE) is currently open.
        Trading hours: 9:15 AM to 3:30 PM IST (Mon-Fri).
        """
        # Get current time in IST
        utc_now = datetime.datetime.utcnow()
        ist_now = utc_now + datetime.timedelta(hours=5, minutes=30)
        
        # Check if it's weekend
        if ist_now.weekday() >= 5: # 5=Sat, 6=Sun
            return False
            
        # Check trading hours
        current_time = ist_now.time()
        market_open = datetime.time(9, 15)
        market_close = datetime.time(15, 30)
        
        return market_open <= current_time <= market_close
