import os
import sqlite3
import pandas as pd
from typing import Optional
import config

class MRAFTFeatureStore:
    """
    A simple SQLite-backed feature store for consistent training/serving features.
    """
    def __init__(self, db_path: str = None):
        if db_path is None:
            self.db_path = os.path.join(config.DATA_DIR, "feature_store.db")
        else:
            self.db_path = db_path
            
        self._init_db()
        
    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        # Create a table to track feature versions or store features
        # In a real setup, we'd have a schema per feature set
        # For simplicity, we'll store features as serialized JSON or individual tables per ticker
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS feature_metadata (
                ticker TEXT,
                timestamp DATETIME,
                num_features INTEGER,
                PRIMARY KEY (ticker, timestamp)
            )
        ''')
        conn.commit()
        conn.close()

    def register_features(self, feature_df: pd.DataFrame, ticker: str, timestamp: pd.Timestamp = None):
        """Stores computed features."""
        if timestamp is None:
            timestamp = pd.Timestamp.now()
            
        conn = sqlite3.connect(self.db_path)
        # Store the actual dataframe in a table named after the ticker
        table_name = f"features_{ticker.replace('.', '_')}"
        feature_df.to_sql(table_name, conn, if_exists='append', index=True)
        
        # Update metadata
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO feature_metadata (ticker, timestamp, num_features) VALUES (?, ?, ?)",
            (ticker, timestamp.strftime('%Y-%m-%d %H:%M:%S'), len(feature_df.columns))
        )
        conn.commit()
        conn.close()
        
    def get_training_features(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Retrieves historical features for training."""
        conn = sqlite3.connect(self.db_path)
        table_name = f"features_{ticker.replace('.', '_')}"
        
        query = f"SELECT * FROM {table_name} WHERE Date >= ? AND Date <= ?"
        try:
            df = pd.read_sql_query(query, conn, params=(start_date, end_date), index_col='Date', parse_dates=['Date'])
        except sqlite3.OperationalError:
            df = pd.DataFrame()
        
        conn.close()
        return df
        
    def get_online_features(self, ticker: str, lookback: int = 60) -> pd.DataFrame:
        """Retrieves latest features for real-time inference."""
        conn = sqlite3.connect(self.db_path)
        table_name = f"features_{ticker.replace('.', '_')}"
        
        # Get the most recent N rows
        query = f"SELECT * FROM {table_name} ORDER BY Date DESC LIMIT ?"
        try:
            df = pd.read_sql_query(query, conn, params=(lookback,), index_col='Date', parse_dates=['Date'])
            df = df.sort_index() # Re-sort ascending
        except sqlite3.OperationalError:
            df = pd.DataFrame()
            
        conn.close()
        return df
