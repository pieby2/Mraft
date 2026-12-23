import yfinance as yf
import pandas as pd
import numpy as np
from typing import Dict

class OptionsDataFetcher:
    """
    Fetches Options Chain data to extract volatility and sentiment features.
    """
    def __init__(self):
        pass
        
    def fetch_options_chain(self, ticker: str) -> tuple:
        """
        Fetches the nearest expiry options chain from yfinance.
        Returns (calls, puts) DataFrames.
        """
        try:
            tkr = yf.Ticker(ticker)
            expirations = tkr.options
            if not expirations:
                return pd.DataFrame(), pd.DataFrame()
                
            # Get nearest expiry
            nearest_expiry = expirations[0]
            opt = tkr.option_chain(nearest_expiry)
            return opt.calls, opt.puts
        except Exception as e:
            print(f"Failed to fetch options for {ticker}: {e}")
            return pd.DataFrame(), pd.DataFrame()

    def compute_pcr(self, calls: pd.DataFrame, puts: pd.DataFrame) -> float:
        """Put/Call Ratio based on Open Interest."""
        if calls.empty or puts.empty:
            return 1.0 # Neutral fallback
            
        call_oi = calls['openInterest'].sum()
        put_oi = puts['openInterest'].sum()
        
        if call_oi == 0:
            return 1.0
            
        return float(put_oi / call_oi)
        
    def compute_max_pain(self, calls: pd.DataFrame, puts: pd.DataFrame) -> float:
        """
        Estimates the Max Pain strike price (where option sellers lose the least).
        """
        if calls.empty or puts.empty:
            return 0.0
            
        strikes = set(calls['strike']).intersection(set(puts['strike']))
        if not strikes:
            return 0.0
            
        min_loss = float('inf')
        max_pain_strike = 0.0
        
        for strike in strikes:
            # Calls in the money
            call_loss = calls[calls['strike'] < strike].apply(
                lambda x: (strike - x['strike']) * x['openInterest'], axis=1
            ).sum()
            # Puts in the money
            put_loss = puts[puts['strike'] > strike].apply(
                lambda x: (x['strike'] - strike) * x['openInterest'], axis=1
            ).sum()
            
            total_loss = call_loss + put_loss
            if total_loss < min_loss:
                min_loss = total_loss
                max_pain_strike = strike
                
        return max_pain_strike

    def get_options_features(self, ticker: str, current_price: float) -> Dict[str, float]:
        """
        Returns aggregated options features.
        """
        calls, puts = self.fetch_options_chain(ticker)
        
        if calls.empty or puts.empty:
            return {
                'put_call_ratio': 1.0,
                'max_pain_distance': 0.0,
                'total_oi': 0.0
            }
            
        pcr = self.compute_pcr(calls, puts)
        max_pain = self.compute_max_pain(calls, puts)
        
        # Distance from current price to max pain (normalized)
        max_pain_dist = (max_pain - current_price) / current_price if current_price > 0 else 0.0
        total_oi = calls['openInterest'].sum() + puts['openInterest'].sum()
        
        return {
            'put_call_ratio': pcr,
            'max_pain_distance': max_pain_dist,
            'total_oi': float(total_oi)
        }
