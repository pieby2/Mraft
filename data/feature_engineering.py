import numpy as np
import pandas as pd
import warnings
from typing import List

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class FeatureEngineer:
    """
    Computes 60+ technical indicators from OHLCV data.
    Implements math for Trend, Momentum, Volatility, Volume, Price Action, Statistical, and Calendar features.
    """
    def __init__(self):
        # Trend
        self.sma_periods = config.SMA_PERIODS
        self.ema_periods = config.EMA_PERIODS
        self.macd_fast = config.MACD_FAST
        self.macd_slow = config.MACD_SLOW
        self.macd_signal = config.MACD_SIGNAL
        self.adx_period = 14
        self.aroon_period = 25
        self.dema_period = 26
        self.tema_period = 26
        
        # Momentum
        self.rsi_period = config.RSI_PERIOD
        self.stoch_k = 14
        self.stoch_d = 3
        self.will_r = 14
        self.roc_periods = config.ROC_PERIODS
        self.cci_period = 20
        self.mfi_period = 14
        self.trix_period = 15
        
        # Volatility
        self.bb_period = config.BOLLINGER_PERIOD
        self.bb_std = config.BOLLINGER_STD
        self.atr_period = config.ATR_PERIOD
        self.hist_vol_periods = config.VOLATILITY_WINDOWS
        
        # Price Action
        self.return_periods = config.RETURN_PERIODS

        self.feature_names = []

    def _calc_ema(self, series: pd.Series, period: int) -> pd.Series:
        return series.ewm(span=period, adjust=False).mean()

    def _calc_rsi(self, series: pd.Series, period: int) -> pd.Series:
        delta = series.diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
        rs = avg_gain / (avg_loss + 1e-9)
        return 100 - (100 / (1 + rs))

    def _calc_tr(self, df: pd.DataFrame) -> pd.Series:
        h_l = df['High'] - df['Low']
        h_c = (df['High'] - df['Close'].shift()).abs()
        l_c = (df['Low'] - df['Close'].shift()).abs()
        return pd.concat([h_l, h_c, l_c], axis=1).max(axis=1)

    def _calc_atr(self, df: pd.DataFrame, period: int) -> pd.Series:
        tr = self._calc_tr(df)
        return tr.ewm(alpha=1/period, adjust=False).mean()

    def _calc_adx(self, df: pd.DataFrame, period: int) -> pd.Series:
        up_move = df['High'] - df['High'].shift(1)
        down_move = df['Low'].shift(1) - df['Low']
        
        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        
        plus_dm = pd.Series(plus_dm, index=df.index)
        minus_dm = pd.Series(minus_dm, index=df.index)
        
        atr = self._calc_atr(df, period)
        plus_di = 100 * (plus_dm.ewm(alpha=1/period, adjust=False).mean() / atr)
        minus_di = 100 * (minus_dm.ewm(alpha=1/period, adjust=False).mean() / atr)
        
        dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di + 1e-9))
        adx = dx.ewm(alpha=1/period, adjust=False).mean()
        return adx

    def _calc_parabolic_sar(self, df: pd.DataFrame, af_start=0.02, af_step=0.02, af_max=0.2) -> pd.Series:
        high = df['High'].values
        low = df['Low'].values
        close = df['Close'].values
        n = len(df)
        
        sar = np.zeros(n)
        if n < 2:
            return pd.Series(sar, index=df.index)
            
        trend = 1
        ep = high[0]
        af = af_start
        sar[0] = low[0]
        
        for i in range(1, n):
            sar[i] = sar[i-1] + af * (ep - sar[i-1])
            
            if trend == 1:
                if low[i] < sar[i]:
                    trend = -1
                    sar[i] = ep
                    ep = low[i]
                    af = af_start
                else:
                    if high[i] > ep:
                        ep = high[i]
                        af = min(af + af_step, af_max)
            else:
                if high[i] > sar[i]:
                    trend = 1
                    sar[i] = ep
                    ep = high[i]
                    af = af_start
                else:
                    if low[i] < ep:
                        ep = low[i]
                        af = min(af + af_step, af_max)
                        
        return pd.Series(sar, index=df.index)

    def _calc_ultimate_oscillator(self, df: pd.DataFrame) -> pd.Series:
        bp = df['Close'] - pd.concat([df['Low'], df['Close'].shift(1)], axis=1).min(axis=1)
        tr = self._calc_tr(df)
        
        avg7 = bp.rolling(7).sum() / tr.rolling(7).sum()
        avg14 = bp.rolling(14).sum() / tr.rolling(14).sum()
        avg28 = bp.rolling(28).sum() / tr.rolling(28).sum()
        
        uo = 100 * (4 * avg7 + 2 * avg14 + avg28) / 7
        return uo

    def compute_multi_timeframe_features(self, df: pd.DataFrame, df_weekly: pd.DataFrame) -> pd.DataFrame:
        """
        Incorporates weekly timeframe features into the daily dataframe.
        """
        if df_weekly.empty:
            return df
            
        # Example: align weekly data to daily
        # Calculate weekly SMA
        df_weekly['Weekly_SMA_10'] = df_weekly['Close'].rolling(window=10).mean()
        df_weekly['Weekly_RSI'] = df_weekly['Close'].pct_change().rolling(window=14).apply(
            lambda x: 100 - (100 / (1 + (x[x > 0].mean() / abs(x[x < 0].mean())))) if abs(x[x < 0].mean()) > 0 else 100
        )
        
        # Merge back to daily using forward fill
        merged = df.join(df_weekly[['Weekly_SMA_10', 'Weekly_RSI']], how='left').ffill()
        return merged
        
    def compute_sector_rotation(self, df: pd.DataFrame, sector_data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculates relative strength of a stock against its sector.
        """
        if sector_data.empty or 'Close' not in sector_data:
            return df
            
        df['Sector_Rel_Strength'] = df['Close'] / sector_data['Close']
        df['Sector_Rel_Momentum'] = df['Sector_Rel_Strength'].pct_change(periods=21)
        return df

    def create_features(self, df: pd.DataFrame, add_live_features: bool = False, ticker: str = None) -> pd.DataFrame:
        """
        Main pipeline to create all technical features.
        """
        # Ensure we have High, Low, Close, Volume
        required = ['Open', 'High', 'Low', 'Close', 'Volume']
        for c in required:
            if c not in df.columns:
                raise ValueError(f"Missing column {c}")
                
        df = self.compute_all_features(df)
        
        if add_live_features and ticker:
            try:
                from data.sentiment_analyzer import SentimentAnalyzer
                from data.options_data import OptionsDataFetcher
                
                # We can't easily fetch historical sentiment for backtesting without a paid API,
                # so we apply the current sentiment/options to the last row, or forward fill if we had history.
                # For this implementation, we just append the columns with default 0s, and fill the last row.
                
                # Init columns with 0
                new_cols = ['sentiment_mean', 'sentiment_std', 'bullish_ratio', 'bearish_ratio', 'news_volume',
                            'put_call_ratio', 'max_pain_distance', 'total_oi']
                for col in new_cols:
                    df[col] = 0.0
                    
                # Fetch live data
                sa = SentimentAnalyzer()
                sent_feat = sa.get_sentiment_features(ticker)
                
                od = OptionsDataFetcher()
                opt_feat = od.get_options_features(ticker, df['Close'].iloc[-1])
                
                # Apply to last row
                last_idx = df.index[-1]
                for k, v in sent_feat.items():
                    df.at[last_idx, k] = v
                for k, v in opt_feat.items():
                    df.at[last_idx, k] = v
                    
            except Exception as e:
                print(f"Warning: Failed to add live features: {e}")
                
        return df

    def compute_all_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # Ensure we have High, Low, Close, Volume
        required = ['Open', 'High', 'Low', 'Close', 'Volume']
        for c in required:
            if c not in df.columns:
                raise ValueError(f"Missing column {c}")
                
        new_features = {}
        
        # 1. Trend (15)
        for p in self.sma_periods:
            new_features[f'SMA_{p}'] = df['Close'].rolling(window=p).mean()
        
        for p in self.ema_periods:
            new_features[f'EMA_{p}'] = self._calc_ema(df['Close'], p)
            
        ema26 = self._calc_ema(df['Close'], self.dema_period)
        ema_ema26 = self._calc_ema(ema26, self.dema_period)
        new_features['DEMA'] = 2 * ema26 - ema_ema26
        
        ema_ema_ema26 = self._calc_ema(ema_ema26, self.tema_period)
        new_features['TEMA'] = 3 * ema26 - 3 * ema_ema26 + ema_ema_ema26
        
        fast_ema = self._calc_ema(df['Close'], self.macd_fast)
        slow_ema = self._calc_ema(df['Close'], self.macd_slow)
        new_features['MACD_line'] = fast_ema - slow_ema
        new_features['MACD_signal'] = self._calc_ema(new_features['MACD_line'], self.macd_signal)
        new_features['MACD_hist'] = new_features['MACD_line'] - new_features['MACD_signal']
        
        new_features['ADX'] = self._calc_adx(df, self.adx_period)
        
        high_idx = df['High'].rolling(self.aroon_period).apply(np.argmax, raw=True)
        low_idx = df['Low'].rolling(self.aroon_period).apply(np.argmin, raw=True)
        new_features['Aroon_Up'] = ((self.aroon_period - (self.aroon_period - 1 - high_idx)) / self.aroon_period) * 100
        new_features['Aroon_Down'] = ((self.aroon_period - (self.aroon_period - 1 - low_idx)) / self.aroon_period) * 100
        
        new_features['PSAR'] = self._calc_parabolic_sar(df)

        # 2. Momentum (12)
        new_features['RSI'] = self._calc_rsi(df['Close'], self.rsi_period)
        
        lowest_low = df['Low'].rolling(self.stoch_k).min()
        highest_high = df['High'].rolling(self.stoch_k).max()
        new_features['Stoch_K'] = 100 * ((df['Close'] - lowest_low) / (highest_high - lowest_low + 1e-9))
        new_features['Stoch_D'] = new_features['Stoch_K'].rolling(self.stoch_d).mean()
        
        new_features['Will_R'] = -100 * ((highest_high - df['Close']) / (highest_high - lowest_low + 1e-9))
        
        for p in self.roc_periods:
            new_features[f'ROC_{p}'] = df['Close'].pct_change(p) * 100
            
        tp = (df['High'] + df['Low'] + df['Close']) / 3
        sma_tp = tp.rolling(self.cci_period).mean()
        mad_tp = tp.rolling(self.cci_period).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        new_features['CCI'] = (tp - sma_tp) / (0.015 * mad_tp + 1e-9)
        
        raw_mf = tp * df['Volume']
        pos_mf = np.where(tp > tp.shift(1), raw_mf, 0.0)
        neg_mf = np.where(tp < tp.shift(1), raw_mf, 0.0)
        pos_mf_sum = pd.Series(pos_mf).rolling(self.mfi_period).sum()
        neg_mf_sum = pd.Series(neg_mf).rolling(self.mfi_period).sum()
        mfi_ratio = pos_mf_sum / (neg_mf_sum + 1e-9)
        new_features['MFI'] = 100 - (100 / (1 + mfi_ratio))
        new_features['MFI'].index = df.index
        
        new_features['Ult_Osc'] = self._calc_ultimate_oscillator(df)
        
        ema1 = self._calc_ema(df['Close'], self.trix_period)
        ema2 = self._calc_ema(ema1, self.trix_period)
        ema3 = self._calc_ema(ema2, self.trix_period)
        new_features['TRIX'] = ema3.pct_change() * 100
        
        # 3. Volatility (10)
        bb_sma = df['Close'].rolling(self.bb_period).mean()
        bb_std = df['Close'].rolling(self.bb_period).std()
        new_features['BB_Mid'] = bb_sma
        new_features['BB_Upper'] = bb_sma + self.bb_std * bb_std
        new_features['BB_Lower'] = bb_sma - self.bb_std * bb_std
        new_features['BB_Width'] = (new_features['BB_Upper'] - new_features['BB_Lower']) / bb_sma
        new_features['BB_PctB'] = (df['Close'] - new_features['BB_Lower']) / (new_features['BB_Upper'] - new_features['BB_Lower'] + 1e-9)
        
        new_features['ATR'] = self._calc_atr(df, self.atr_period)
        
        keltner_ma = self._calc_ema(df['Close'], 20)
        new_features['Keltner_Upper'] = keltner_ma + 2 * new_features['ATR']
        new_features['Keltner_Lower'] = keltner_ma - 2 * new_features['ATR']
        
        for p in self.hist_vol_periods:
            # Annualized historical volatility
            log_returns = np.log(df['Close'] / df['Close'].shift(1))
            new_features[f'Hist_Vol_{p}'] = log_returns.rolling(p).std() * np.sqrt(252)
            
        # 4. Volume (6)
        obv = np.where(df['Close'] > df['Close'].shift(1), df['Volume'], 
                       np.where(df['Close'] < df['Close'].shift(1), -df['Volume'], 0))
        new_features['OBV'] = pd.Series(obv, index=df.index).cumsum()
        
        cum_vol = df['Volume'].cumsum()
        cum_vol_price = (tp * df['Volume']).cumsum()
        new_features['VWAP'] = cum_vol_price / (cum_vol + 1e-9)
        
        vol_sma20 = df['Volume'].rolling(20).mean()
        new_features['Vol_SMA_Ratio'] = df['Volume'] / (vol_sma20 + 1e-9)
        
        clv = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low'] + 1e-9)
        new_features['Acc_Dist'] = (clv * df['Volume']).cumsum()
        
        mf_mult = ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low'] + 1e-9)
        mf_vol = mf_mult * df['Volume']
        new_features['CMF'] = mf_vol.rolling(20).sum() / (df['Volume'].rolling(20).sum() + 1e-9)
        
        new_features['EFI'] = (df['Close'] - df['Close'].shift(1)) * df['Volume']
        
        # 5. Price Action (12)
        for p in self.return_periods:
            new_features[f'Returns_{p}d'] = df['Close'].pct_change(p)
            
        new_features['Log_Return_1d'] = np.log(df['Close'] / df['Close'].shift(1))
        new_features['HL_Range'] = (df['High'] - df['Low']) / df['Close']
        new_features['Gap_Pct'] = (df['Open'] - df['Close'].shift(1)) / df['Close'].shift(1)
        
        for p in self.sma_periods:
            new_features[f'Close_SMA_{p}_Ratio'] = df['Close'] / new_features[f'SMA_{p}']
            
        # 6. Statistical (6)
        # rolling skewness and kurtosis
        returns_1d = df['Close'].pct_change()
        new_features['Roll_Skew'] = returns_1d.rolling(21).skew()
        new_features['Roll_Kurt'] = returns_1d.rolling(21).kurt()
        
        # Z-score (21)
        roll_mean_21 = df['Close'].rolling(21).mean()
        roll_std_21 = df['Close'].rolling(21).std()
        new_features['Z_Score'] = (df['Close'] - roll_mean_21) / (roll_std_21 + 1e-9)
        
        new_features['AutoCorr_1'] = returns_1d.rolling(21).apply(lambda x: pd.Series(x).autocorr(lag=1), raw=False)
        new_features['AutoCorr_5'] = returns_1d.rolling(21).apply(lambda x: pd.Series(x).autocorr(lag=5), raw=False)
        
        # Hurst Exponent Approx (simplified rolling variance ratio)
        lag2 = returns_1d.rolling(2).sum().rolling(20).var()
        lag1 = returns_1d.rolling(20).var()
        # Hurst approx using variance ratio
        new_features['Hurst_Approx'] = np.log2(lag2 / (lag1 + 1e-9)) / 2

        # 7. Calendar (5)
        # Using DataFrame index assuming it's a DatetimeIndex
        if isinstance(df.index, pd.DatetimeIndex):
            new_features['Day_of_Week'] = df.index.dayofweek
            new_features['Month'] = df.index.month
            new_features['Quarter'] = df.index.quarter
            new_features['Is_Month_End'] = df.index.is_month_end.astype(int)
            new_features['Is_Quarter_End'] = df.index.is_quarter_end.astype(int)
        else:
            # Fallback to zeros if index is not datetime
            n = len(df)
            new_features['Day_of_Week'] = np.zeros(n)
            new_features['Month'] = np.zeros(n)
            new_features['Quarter'] = np.zeros(n)
            new_features['Is_Month_End'] = np.zeros(n)
            new_features['Is_Quarter_End'] = np.zeros(n)
            
        # Combine all features
        feature_df = pd.DataFrame(new_features, index=df.index)
        
        # Concatenate original df and features
        res_df = pd.concat([df, feature_df], axis=1)
        
        # Drop rows with NaN caused by rolling windows
        res_df.dropna(inplace=True)
        
        self.feature_names = list(new_features.keys())
        return res_df
        
    def get_feature_names(self) -> List[str]:
        return self.feature_names
