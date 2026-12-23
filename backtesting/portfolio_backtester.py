import pandas as pd
import numpy as np
from typing import Dict, List, Any
import config
from backtesting.risk_manager import RiskManager
from backtesting.slippage_model import SlippageModel

class PortfolioBacktester:
    """
    Simulates portfolio-level trading across multiple stocks simultaneously,
    enforcing portfolio-level risk constraints and calculating aggregate metrics.
    """
    def __init__(self, initial_capital: float = None):
        self.initial_capital = initial_capital or config.BACKTEST_INITIAL_CAPITAL
        self.risk_manager = RiskManager()
        self.slippage_model = SlippageModel()
        
        self.max_portfolio_exposure = 0.60 # Max 60% of capital deployed at once
        
    def run_portfolio_backtest(self, all_signals: pd.DataFrame, all_prices: pd.DataFrame) -> Dict[str, Any]:
        """
        all_signals: df with columns [date, ticker, signal, confidence, predicted_return]
        all_prices: df with dates as index and tickers as columns
        """
        dates = sorted(all_signals['date'].unique())
        
        portfolio_value = self.initial_capital
        cash = self.initial_capital
        positions = {ticker: 0.0 for ticker in all_prices.columns} # ticker -> shares
        
        history = []
        trades = []
        
        for date in dates:
            day_signals = all_signals[all_signals['date'] == date]
            day_prices = all_prices.loc[date] if date in all_prices.index else pd.Series()
            
            if day_prices.empty:
                continue
                
            # 1. Update current portfolio value
            current_equity = cash
            for ticker, shares in positions.items():
                if ticker in day_prices and pd.notna(day_prices[ticker]):
                    current_equity += shares * day_prices[ticker]
                    
            # Check portfolio-level drawdown halt
            # (In a real implementation, we'd pass the history series to risk_manager.check_drawdown)
            
            # 2. Process Sells
            sell_signals = day_signals[day_signals['signal'] == 'SELL']
            for _, row in sell_signals.iterrows():
                ticker = row['ticker']
                if positions.get(ticker, 0) > 0 and ticker in day_prices:
                    base_price = day_prices[ticker]
                    # Apply realistic slippage based on standard metrics
                    execution_price = self.slippage_model.estimate_execution_price(
                        base_price, order_size=positions[ticker], side='SELL', avg_volume=1000000, volatility=0.02
                    )
                    
                    revenue = positions[ticker] * execution_price
                    cost = revenue * config.BACKTEST_TRANSACTION_COST
                    
                    cash += (revenue - cost)
                    trades.append({'date': date, 'ticker': ticker, 'action': 'SELL', 
                                   'shares': positions[ticker], 'price': execution_price, 'pnl': 0}) # PnL simplified
                    positions[ticker] = 0
            
            # 3. Process Buys
            buy_signals = day_signals[day_signals['signal'] == 'BUY']
            if not buy_signals.empty:
                # Filter out stocks we already own
                buy_signals = buy_signals[~buy_signals['ticker'].isin([t for t, s in positions.items() if s > 0])]
                
                # Sort by confidence
                buy_signals = buy_signals.sort_values(by='confidence', ascending=False)
                
                # Determine how much capital to deploy based on portfolio constraints
                max_allowed_exposure = current_equity * self.max_portfolio_exposure
                current_exposure = current_equity - cash
                available_to_deploy = max(0, max_allowed_exposure - current_exposure)
                
                if available_to_deploy > 0 and not buy_signals.empty:
                    # Allocate equally among top signals for simplicity, or use Kelly
                    allocation_per_stock = available_to_deploy / len(buy_signals)
                    
                    for _, row in buy_signals.iterrows():
                        ticker = row['ticker']
                        if ticker in day_prices and pd.notna(day_prices[ticker]):
                            base_price = day_prices[ticker]
                            
                            # Kelly Sizing based on confidence
                            kelly_fraction = self.risk_manager.kelly_position_sizing(row['confidence'], historical_win_rate=0.55)
                            trade_value = min(allocation_per_stock, current_equity * kelly_fraction)
                            trade_value = self.risk_manager.check_position_size(trade_value, current_equity)
                            
                            if cash >= trade_value:
                                execution_price = self.slippage_model.estimate_execution_price(
                                    base_price, order_size=trade_value/base_price, side='BUY', avg_volume=1000000, volatility=0.02
                                )
                                cost_per_share = execution_price * (1 + config.BACKTEST_TRANSACTION_COST)
                                shares_to_buy = int(trade_value / cost_per_share)
                                
                                if shares_to_buy > 0:
                                    cash -= (shares_to_buy * cost_per_share)
                                    positions[ticker] += shares_to_buy
                                    trades.append({'date': date, 'ticker': ticker, 'action': 'BUY', 
                                                   'shares': shares_to_buy, 'price': execution_price})

            # Record EOD State
            end_of_day_value = cash + sum([positions[t] * day_prices[t] for t in positions if t in day_prices and pd.notna(day_prices[t])])
            history.append({'date': date, 'portfolio_value': end_of_day_value, 'cash': cash})
            
        history_df = pd.DataFrame(history).set_index('date')
        trades_df = pd.DataFrame(trades)
        
        # Calculate VaR
        returns = history_df['portfolio_value'].pct_change().dropna()
        var_95 = self.risk_manager.compute_var(returns)
        cvar_95 = self.risk_manager.compute_cvar(returns)
        
        return {
            'history': history_df,
            'trades': trades_df,
            'var_95': var_95,
            'cvar_95': cvar_95,
            'total_return': (history_df['portfolio_value'].iloc[-1] / self.initial_capital) - 1 if not history_df.empty else 0.0
        }
