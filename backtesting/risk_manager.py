import os
import sys
import numpy as np
import pandas as pd

# Add parent directory to path to allow importing config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class RiskManager:
    def __init__(self):
        self.max_drawdown = config.RISK_MAX_DRAWDOWN
        self.max_position_pct = config.RISK_MAX_POSITION_PCT
        self.daily_loss_limit = config.RISK_DAILY_LOSS_LIMIT
        self.stop_loss_atr_mult = config.RISK_STOP_LOSS_ATR_MULT
        self.take_profit_atr_mult = config.RISK_TAKE_PROFIT_ATR_MULT
        self.kelly_fraction = config.RISK_KELLY_FRACTION
        self.cooldown_days = config.RISK_COOLDOWN_DAYS

    def check_position_size(self, proposed_trade_value: float, portfolio_value: float) -> float:
        """Enforces max position percentage"""
        max_allowed_value = portfolio_value * self.max_position_pct
        return min(proposed_trade_value, max_allowed_value)

    def kelly_criterion(self, win_rate: float, avg_win: float, avg_loss: float) -> float:
        """Computes optimal fraction using Kelly Criterion"""
        if avg_loss == 0:
            return 1.0  # Cannot compute, return max
            
        win_loss_ratio = avg_win / abs(avg_loss)
        kelly_pct = win_rate - ((1 - win_rate) / win_loss_ratio)
        
        # Return fractional kelly, bounded between 0 and 1
        return max(0.0, min(1.0, kelly_pct * self.kelly_fraction))

    def compute_stop_loss(self, entry_price: float, atr: float) -> float:
        """Computes stop loss price using ATR multiplier"""
        return entry_price - (atr * self.stop_loss_atr_mult)

    def compute_take_profit(self, entry_price: float, atr: float) -> float:
        """Computes take profit price"""
        return entry_price + (atr * self.take_profit_atr_mult)

    def check_drawdown(self, portfolio_values: pd.Series) -> bool:
        """Returns True if drawdown limit is hit and trading should halt"""
        if len(portfolio_values) < 2:
            return False
            
        rolling_max = portfolio_values.cummax()
        current_drawdown = (portfolio_values.iloc[-1] - rolling_max.iloc[-1]) / rolling_max.iloc[-1]
        
        # Since drawdown is negative, check if it is less than -max_drawdown
        return current_drawdown <= -self.max_drawdown

    def compute_var(self, returns: pd.Series, confidence: float = 0.95) -> float:
        """Historical Value at Risk (VaR)"""
        if returns.empty:
            return 0.0
        return np.percentile(returns, (1 - confidence) * 100)
        
    def compute_cvar(self, returns: pd.Series, confidence: float = 0.95) -> float:
        """Conditional Value at Risk (Expected Shortfall)"""
        if returns.empty:
            return 0.0
        var = self.compute_var(returns, confidence)
        return returns[returns <= var].mean()
        
    def kelly_position_sizing(self, signal_confidence: float, historical_win_rate: float = 0.55, win_loss_ratio: float = 1.5) -> float:
        """
        Dynamically adjusts position size based on model confidence.
        Uses a modified Kelly Criterion.
        """
        # Blended win rate based on model confidence and historical baseline
        implied_win_rate = (signal_confidence + historical_win_rate) / 2.0
        
        kelly_pct = implied_win_rate - ((1 - implied_win_rate) / win_loss_ratio)
        return max(0.0, min(1.0, kelly_pct * self.kelly_fraction))

    def check_daily_loss(self, today_return: float) -> bool:
        """Returns True if daily loss limit is hit"""
        return today_return <= -self.daily_loss_limit

    def apply_risk_controls(self, trade_signal: dict, portfolio_state: dict, market_data: dict) -> dict:
        """
        Applies holistic risk controls on a proposed trade signal.
        Filters out trades if risk limits are breached.
        """
        signal_type = trade_signal.get('signal', 'HOLD')
        if signal_type != 'BUY':
            return trade_signal
            
        # Check portfolio drawdown
        if self.check_drawdown(portfolio_state.get('history', pd.Series())):
            trade_signal['signal'] = 'HOLD'
            trade_signal['reason'] = 'max_drawdown_hit'
            return trade_signal
            
        # Check daily loss
        if self.check_daily_loss(portfolio_state.get('today_return', 0.0)):
            trade_signal['signal'] = 'HOLD'
            trade_signal['reason'] = 'daily_loss_limit_hit'
            return trade_signal
            
        # Adjust position size based on max percentage
        proposed_value = trade_signal.get('proposed_value', 0.0)
        portfolio_val = portfolio_state.get('total_value', 1.0)
        adjusted_value = self.check_position_size(proposed_value, portfolio_val)
        
        # Apply Kelly fraction if historical performance is available
        win_rate = portfolio_state.get('win_rate', 0.5)
        avg_win = portfolio_state.get('avg_win', 0.02)
        avg_loss = portfolio_state.get('avg_loss', 0.01)
        kelly_pct = self.kelly_criterion(win_rate, avg_win, avg_loss)
        
        final_value = adjusted_value * kelly_pct
        
        if final_value < (portfolio_val * 0.01):  # Min 1% to trade
            trade_signal['signal'] = 'HOLD'
            trade_signal['reason'] = 'position_too_small_after_kelly'
            return trade_signal
            
        trade_signal['adjusted_value'] = final_value
        
        # Set stops
        entry = market_data.get('price', 0.0)
        atr = market_data.get('atr', entry * 0.01) # Default 1% ATR
        trade_signal['stop_loss'] = self.compute_stop_loss(entry, atr)
        trade_signal['take_profit'] = self.compute_take_profit(entry, atr)
        
        return trade_signal
