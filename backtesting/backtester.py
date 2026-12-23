import os
import sys
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any

# Add parent directory to path to allow importing config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

@dataclass
class BacktestResult:
    portfolio_values: pd.Series
    trades: pd.DataFrame
    metrics: Dict[str, float]
    daily_returns: pd.Series

class WalkForwardBacktester:
    def __init__(self, initial_capital: float = None, transaction_cost: float = None, slippage: float = None):
        self.initial_capital = initial_capital if initial_capital is not None else config.BACKTEST_INITIAL_CAPITAL
        self.transaction_cost = transaction_cost if transaction_cost is not None else config.BACKTEST_TRANSACTION_COST
        self.slippage = slippage if slippage is not None else config.BACKTEST_SLIPPAGE
        
        try:
            from backtesting.slippage_model import SlippageModel
            self.slippage_model = SlippageModel(fixed_bps=self.slippage * 10000)
        except ImportError:
            self.slippage_model = None

    def run_backtest(self, signals_df: pd.DataFrame, prices_df: pd.DataFrame) -> BacktestResult:
        """
        Simulates portfolio day by day.
        signals_df: columns: ticker, date, signal (BUY/HOLD/SELL), confidence, predicted_return
        prices_df: rows: dates, columns: tickers
        """
        dates = sorted(signals_df['date'].unique())
        
        portfolio_value = self.initial_capital
        cash = self.initial_capital
        positions = {}  # ticker -> shares
        
        portfolio_values = []
        trades_list = []
        
        for date in dates:
            day_signals = signals_df[signals_df['date'] == date]
            day_prices = prices_df.loc[date] if date in prices_df.index else pd.Series()
            
            if day_prices.empty:
                continue
                
            # Current portfolio value before trades
            current_value = cash
            for ticker, shares in positions.items():
                if ticker in day_prices:
                    current_value += shares * day_prices[ticker]
            
            # Simple equal weight allocation for BUY signals (ignoring risk manager for simple backtest logic)
            buy_signals = day_signals[day_signals['signal'] == 'BUY']
            sell_signals = day_signals[day_signals['signal'] == 'SELL']
            
            # Execute sells
            for _, row in sell_signals.iterrows():
                ticker = row['ticker']
                if ticker in positions and positions[ticker] > 0 and ticker in day_prices:
                    price = day_prices[ticker] * (1 - self.slippage)
                    shares = positions[ticker]
                    revenue = shares * price
                    cost = revenue * self.transaction_cost
                    cash += (revenue - cost)
                    positions[ticker] = 0
                    
                    trades_list.append({
                        'date': date, 'ticker': ticker, 'action': 'SELL', 
                        'price': price, 'shares': shares, 'value': revenue - cost
                    })
                    
            # Execute buys
            if len(buy_signals) > 0:
                allocation_per_stock = cash / len(buy_signals)
                for _, row in buy_signals.iterrows():
                    ticker = row['ticker']
                    if ticker in day_prices:
                        price = day_prices[ticker] * (1 + self.slippage)
                        cost_per_share = price * (1 + self.transaction_cost)
                        shares_to_buy = int(allocation_per_stock // cost_per_share)
                        
                        if shares_to_buy > 0:
                            total_cost = shares_to_buy * cost_per_share
                            cash -= total_cost
                            positions[ticker] = positions.get(ticker, 0) + shares_to_buy
                            
                            trades_list.append({
                                'date': date, 'ticker': ticker, 'action': 'BUY', 
                                'price': price, 'shares': shares_to_buy, 'value': total_cost
                            })
                            
            # End of day portfolio value
            eod_value = cash
            for ticker, shares in positions.items():
                if ticker in day_prices:
                    eod_value += shares * day_prices[ticker]
                    
            portfolio_values.append({'date': date, 'value': eod_value})
            
        pv_df = pd.DataFrame(portfolio_values).set_index('date')['value']
        trades_df = pd.DataFrame(trades_list) if trades_list else pd.DataFrame(columns=['date', 'ticker', 'action', 'price', 'shares', 'value'])
        
        # Benchmark for metrics (assuming equal weight buy and hold)
        # Not requested in signature, but compute_metrics takes benchmark_values
        
        return BacktestResult(
            portfolio_values=pv_df,
            trades=trades_df,
            metrics={},
            daily_returns=pv_df.pct_change().fillna(0)
        )

    def walk_forward_split(self, dates: List[Any], train_days: int, test_days: int, step_days: int) -> List[Tuple[List[Any], List[Any]]]:
        splits = []
        n = len(dates)
        start_idx = 0
        
        while start_idx + train_days + test_days <= n:
            train_idx = list(range(start_idx, start_idx + train_days))
            test_idx = list(range(start_idx + train_days, start_idx + train_days + test_days))
            
            train_dates = [dates[i] for i in train_idx]
            test_dates = [dates[i] for i in test_idx]
            splits.append((train_dates, test_dates))
            
            start_idx += step_days
            
        return splits

    def compute_metrics(self, portfolio_values: pd.Series, benchmark_values: pd.Series = None) -> Dict[str, float]:
        returns = portfolio_values.pct_change().dropna()
        
        total_return = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) - 1
        days = len(portfolio_values)
        years = days / 252
        cagr = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
        
        volatility = returns.std() * np.sqrt(252)
        sharpe_ratio = (cagr - 0.0) / volatility if volatility > 0 else 0
        
        downside_returns = returns[returns < 0]
        downside_vol = downside_returns.std() * np.sqrt(252)
        sortino_ratio = (cagr - 0.0) / downside_vol if downside_vol > 0 else 0
        
        drawdowns = self.compute_drawdowns(portfolio_values)
        max_drawdown = drawdowns.min()
        calmar_ratio = cagr / abs(max_drawdown) if max_drawdown < 0 else 0
        
        # Drawdown duration approximation
        is_dd = drawdowns < 0
        max_drawdown_duration = is_dd.groupby((~is_dd).cumsum()).sum().max()
        
        metrics = {
            'total_return': total_return,
            'annualized_return': cagr,
            'sharpe_ratio': sharpe_ratio,
            'sortino_ratio': sortino_ratio,
            'calmar_ratio': calmar_ratio,
            'max_drawdown': max_drawdown,
            'max_drawdown_duration': float(max_drawdown_duration),
            'win_rate': float((returns > 0).mean()),
            'profit_factor': abs(returns[returns > 0].sum() / returns[returns < 0].sum()) if returns[returns < 0].sum() != 0 else float('inf'),
            'avg_trade_return': float(returns.mean()),
            'avg_win': float(returns[returns > 0].mean()) if len(returns[returns > 0]) > 0 else 0.0,
            'avg_loss': float(returns[returns < 0].mean()) if len(returns[returns < 0]) > 0 else 0.0,
            'num_trades': len(returns), # Approximate as days traded
            'avg_trade_duration': 1.0,  # Placeholder
            'information_ratio': 0.0,
            'alpha': 0.0,
            'beta': 0.0
        }
        
        if benchmark_values is not None:
            bench_returns = benchmark_values.pct_change().dropna()
            # Align indices
            common_idx = returns.index.intersection(bench_returns.index)
            r = returns.loc[common_idx]
            b = bench_returns.loc[common_idx]
            
            active_returns = r - b
            ir = (active_returns.mean() / active_returns.std()) * np.sqrt(252) if active_returns.std() > 0 else 0
            
            cov = np.cov(r, b)[0][1]
            var = np.var(b)
            beta = cov / var if var > 0 else 0
            
            bench_cagr = (benchmark_values.iloc[-1] / benchmark_values.iloc[0]) ** (1 / years) - 1
            alpha = cagr - (0.0 + beta * (bench_cagr - 0.0))
            
            metrics['information_ratio'] = ir
            metrics['alpha'] = alpha
            metrics['beta'] = beta
            
        return metrics

    def compute_drawdowns(self, portfolio_values: pd.Series) -> pd.Series:
        rolling_max = portfolio_values.cummax()
        drawdowns = (portfolio_values - rolling_max) / rolling_max
        return drawdowns

    def generate_report(self, result: BacktestResult) -> str:
        m = result.metrics
        report = f"--- Walk-Forward Backtest Report ---\n"
        report += f"Total Return:       {m.get('total_return', 0):.2%}\n"
        report += f"CAGR:               {m.get('annualized_return', 0):.2%}\n"
        report += f"Sharpe Ratio:       {m.get('sharpe_ratio', 0):.2f}\n"
        report += f"Sortino Ratio:      {m.get('sortino_ratio', 0):.2f}\n"
        report += f"Max Drawdown:       {m.get('max_drawdown', 0):.2%}\n"
        report += f"Win Rate:           {m.get('win_rate', 0):.2%}\n"
        report += f"Alpha:              {m.get('alpha', 0):.4f}\n"
        report += f"Beta:               {m.get('beta', 0):.2f}\n"
        return report
