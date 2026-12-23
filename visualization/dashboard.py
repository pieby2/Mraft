import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.dates as mdates
import config

class MRAFTDashboard:
    def __init__(self, save_dir=config.PLOTS_DIR):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Set matplotlib rcParams for publication quality
        plt.rcParams.update({
            'font.family': 'serif',
            'font.size': 12,
            'figure.autolayout': True, # tight_layout equivalent
            'savefig.dpi': 300,
            'axes.grid': True,
            'grid.alpha': 0.3,
            'axes.spines.top': False,
            'axes.spines.right': False
        })
        
    def plot_equity_curve(self, portfolio_values, benchmark_values, baseline_values_dict, save_path):
        """1. plot_equity_curve"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        ax.plot(portfolio_values.index, portfolio_values.values, label='MRAFT Strategy', color='blue', linewidth=2)
        ax.plot(benchmark_values.index, benchmark_values.values, label='Buy & Hold (Benchmark)', color='black', linestyle='--')
        
        for name, values in baseline_values_dict.items():
            ax.plot(values.index, values.values, label=name, alpha=0.7)
            
        ax.set_title("Strategy vs Benchmarks Equity Curve")
        ax.set_xlabel("Date")
        ax.set_ylabel("Portfolio Value")
        ax.legend(loc='best')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.autofmt_xdate()
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)

    def plot_drawdown(self, portfolio_values, save_path):
        """2. plot_drawdown"""
        rolling_max = portfolio_values.cummax()
        drawdown = (portfolio_values - rolling_max) / rolling_max
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.fill_between(drawdown.index, drawdown.values, 0, color='red', alpha=0.3)
        ax.plot(drawdown.index, drawdown.values, color='red', linewidth=1)
        
        max_dd_idx = drawdown.idxmin()
        max_dd_val = drawdown.min()
        ax.scatter(max_dd_idx, max_dd_val, color='darkred', zorder=5)
        ax.annotate(f'Max DD: {max_dd_val:.2%}', (max_dd_idx, max_dd_val), 
                    xytext=(10, -10), textcoords='offset points', color='darkred')
        
        ax.set_title("Underwater Equity Plot (Drawdown)")
        ax.set_xlabel("Date")
        ax.set_ylabel("Drawdown")
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.autofmt_xdate()
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)

    def plot_monthly_returns_heatmap(self, daily_returns, save_path):
        """3. plot_monthly_returns_heatmap"""
        monthly_returns = daily_returns.resample('ME').apply(lambda x: (1 + x).prod() - 1)
        df = pd.DataFrame({'Return': monthly_returns})
        df['Year'] = df.index.year
        df['Month'] = df.index.month
        
        pivot_table = df.pivot(index='Year', columns='Month', values='Return')
        pivot_table.columns = [pd.to_datetime(str(m), format='%m').strftime('%b') for m in pivot_table.columns]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(pivot_table, annot=True, fmt=".2%", cmap="RdYlGn", center=0, ax=ax, cbar_kws={'label': 'Monthly Return'})
        ax.set_title("Monthly Returns Heatmap")
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)

    def plot_regime_timeline(self, prices, regime_labels, regime_names, save_path):
        """4. plot_regime_timeline"""
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(prices.index, prices.values, color='black', linewidth=1.5, label='Price')
        
        colors = ['green', 'red', 'yellow', 'purple']
        
        # We assume regime_labels are 0-indexed aligned with regime_names
        for i, regime in enumerate(regime_names):
            mask = regime_labels == i
            ax.fill_between(prices.index, prices.min(), prices.max(), where=mask,
                            color=colors[i % len(colors)], alpha=0.3, label=regime)
            
        ax.set_title("Market Regime Timeline")
        ax.set_xlabel("Date")
        ax.set_ylabel("Price")
        ax.legend(loc='upper left')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.autofmt_xdate()
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)

    def plot_trade_distribution(self, trades_df, save_path):
        """5. plot_trade_distribution
        trades_df: pd.DataFrame with 'PnL' column
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        wins = trades_df[trades_df['PnL'] > 0]['PnL']
        losses = trades_df[trades_df['PnL'] <= 0]['PnL']
        
        ax.hist(wins, bins=30, color='green', alpha=0.6, label='Winning Trades')
        ax.hist(losses, bins=30, color='red', alpha=0.6, label='Losing Trades')
        
        ax.axvline(0, color='black', linestyle='--', linewidth=1)
        
        win_rate = len(wins) / len(trades_df) if len(trades_df) > 0 else 0
        ax.annotate(f'Win Rate: {win_rate:.1%}', xy=(0.05, 0.95), xycoords='axes fraction', 
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))
        
        ax.set_title("Distribution of Trade P&L")
        ax.set_xlabel("Profit / Loss")
        ax.set_ylabel("Frequency")
        ax.legend()
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)

    def plot_rolling_sharpe(self, daily_returns, window=63, save_path="rolling_sharpe.png"):
        """6. plot_rolling_sharpe"""
        fig, ax = plt.subplots(figsize=(10, 5))
        
        rolling_sharpe = daily_returns.rolling(window).apply(
            lambda x: (x.mean() / x.std()) * np.sqrt(252) if x.std() != 0 else 0
        )
        
        overall_sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() != 0 else 0
        
        ax.plot(rolling_sharpe.index, rolling_sharpe.values, color='royalblue')
        ax.axhline(0, color='black', linestyle='-', linewidth=1)
        ax.axhline(overall_sharpe, color='red', linestyle='--', label=f'Overall Sharpe: {overall_sharpe:.2f}')
        
        ax.set_title(f"Rolling {window}-Day Sharpe Ratio")
        ax.set_xlabel("Date")
        ax.set_ylabel("Sharpe Ratio")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.autofmt_xdate()
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)

    def plot_feature_importance(self, feature_names, importances, save_path, top_n=25):
        """7. plot_feature_importance"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Sort and take top N
        sorted_idx = np.argsort(importances)[-top_n:]
        top_features = [feature_names[i] for i in sorted_idx]
        top_importances = [importances[i] for i in sorted_idx]
        
        ax.barh(top_features, top_importances, color='teal')
        ax.set_title(f"Top {top_n} Feature Importances")
        ax.set_xlabel("Importance")
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)

    def plot_cumulative_return_by_regime(self, daily_returns, regime_labels, save_path):
        """8. plot_cumulative_return_by_regime"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        unique_regimes = np.unique(regime_labels)
        for r in unique_regimes:
            mask = regime_labels == r
            regime_rets = daily_returns.copy()
            regime_rets[~mask] = 0.0  # Zero out returns when not in regime
            cum_rets = (1 + regime_rets).cumprod() - 1
            ax.plot(cum_rets.index, cum_rets.values, label=f'Regime {r}')
            
        ax.set_title("Cumulative Returns by Market Regime")
        ax.set_xlabel("Date")
        ax.set_ylabel("Cumulative Return")
        ax.legend()
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        fig.autofmt_xdate()
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)

    def plot_correlation_matrix(self, returns_df, save_path):
        """9. plot_correlation_matrix"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        corr = returns_df.corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, fmt=".2f", ax=ax, square=True)
        ax.set_title("Stock Return Correlations")
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)

    def plot_prediction_accuracy(self, y_true, y_pred, save_path):
        """10. plot_prediction_accuracy"""
        fig, ax = plt.subplots(figsize=(8, 8))
        
        ax.scatter(y_true, y_pred, alpha=0.5, color='darkorange', edgecolor='k')
        
        # Regression line
        if len(y_true) > 1:
            m, b = np.polyfit(y_true, y_pred, 1)
            ax.plot(y_true, m*np.array(y_true) + b, color='red', linewidth=2)
        
            # R^2
            ss_res = np.sum((np.array(y_true) - np.array(y_pred))**2)
            ss_tot = np.sum((np.array(y_true) - np.mean(y_true))**2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
            
            ax.annotate(f'R² = {r2:.3f}', xy=(0.05, 0.95), xycoords='axes fraction', 
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="black", alpha=0.8))
        
        ax.set_title("Predicted vs Actual Returns")
        ax.set_xlabel("Actual Returns")
        ax.set_ylabel("Predicted Returns")
        
        plt.savefig(os.path.join(self.save_dir, save_path))
        plt.close(fig)
        
    def generate_full_report(self, results_dict, save_dir=None):
        if save_dir is not None:
            self.save_dir = save_dir
            os.makedirs(self.save_dir, exist_ok=True)
            
        if 'portfolio_values' in results_dict and 'benchmark_values' in results_dict and 'baseline_values_dict' in results_dict:
            self.plot_equity_curve(results_dict['portfolio_values'], results_dict['benchmark_values'], results_dict['baseline_values_dict'], 'equity_curve.png')
            
        if 'portfolio_values' in results_dict:
            self.plot_drawdown(results_dict['portfolio_values'], 'drawdown.png')
            
        if 'daily_returns' in results_dict:
            self.plot_monthly_returns_heatmap(results_dict['daily_returns'], 'monthly_returns_heatmap.png')
            self.plot_rolling_sharpe(results_dict['daily_returns'], window=63, save_path='rolling_sharpe.png')
            
        if 'prices' in results_dict and 'regime_labels' in results_dict and 'regime_names' in results_dict:
            self.plot_regime_timeline(results_dict['prices'], results_dict['regime_labels'], results_dict['regime_names'], 'regime_timeline.png')
            
        if 'trades_df' in results_dict:
            self.plot_trade_distribution(results_dict['trades_df'], 'trade_distribution.png')
            
        if 'feature_names' in results_dict and 'importances' in results_dict:
            self.plot_feature_importance(results_dict['feature_names'], results_dict['importances'], 'feature_importance.png')
            
        if 'daily_returns' in results_dict and 'regime_labels_aligned' in results_dict:
            self.plot_cumulative_return_by_regime(results_dict['daily_returns'], results_dict['regime_labels_aligned'], 'cumulative_return_by_regime.png')
            
        if 'returns_df' in results_dict:
            self.plot_correlation_matrix(results_dict['returns_df'], 'correlation_matrix.png')
            
        if 'y_true' in results_dict and 'y_pred' in results_dict:
            self.plot_prediction_accuracy(results_dict['y_true'], results_dict['y_pred'], 'prediction_accuracy.png')
