import math

class SlippageModel:
    """
    Models realistic slippage for backtesting, considering order size and liquidity.
    """
    def __init__(self, fixed_bps: float = 5.0):
        self.fixed_bps = fixed_bps / 10000.0
        
    def linear_slippage(self, order_size: float, avg_volume: float, impact_factor: float = 0.1) -> float:
        """
        Slippage is linearly proportional to the ratio of order size to average volume.
        """
        if avg_volume <= 0:
            return self.fixed_bps
        participation_rate = min(1.0, order_size / avg_volume)
        return participation_rate * impact_factor
        
    def square_root_slippage(self, order_size: float, avg_volume: float, volatility: float, impact_factor: float = 0.1) -> float:
        """
        Almgren-Chriss style square-root impact model.
        Cost = volatility * impact_factor * sqrt(order_size / avg_volume)
        """
        if avg_volume <= 0:
            return self.fixed_bps
        participation_rate = min(1.0, order_size / avg_volume)
        impact = volatility * impact_factor * math.sqrt(participation_rate)
        # Bounded between a fixed minimum and a realistic maximum impact
        return max(self.fixed_bps, min(impact, 0.05))
        
    def estimate_execution_price(self, base_price: float, order_size: float, side: str, avg_volume: float = 1000000, volatility: float = 0.02) -> float:
        """
        Returns the expected fill price after slippage.
        """
        # For simplicity, if we don't have volume/volatility, fallback to fixed bps
        if avg_volume <= 0:
            slippage_pct = self.fixed_bps
        else:
            slippage_pct = self.square_root_slippage(order_size, avg_volume, volatility)
            
        if side.upper() == 'BUY':
            return base_price * (1 + slippage_pct)
        elif side.upper() == 'SELL':
            return base_price * (1 - slippage_pct)
        else:
            return base_price
