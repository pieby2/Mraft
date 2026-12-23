import random
import time
from datetime import datetime, timedelta

class TWAPExecutor:
    def __init__(self):
        pass

    def execute(self, ticker, quantity, action, base_price, duration_minutes=30):
        slices = random.randint(6, 10)
        slice_qty = quantity // slices
        remainder = quantity % slices
        
        fills = []
        cum_qty = 0
        current_time = datetime.now()
        interval = timedelta(minutes=duration_minutes / slices)
        
        total_value = 0
        current_price = base_price
        
        for i in range(slices):
            qty = slice_qty + (remainder if i == slices - 1 else 0)
            cum_qty += qty
            
            # Random walk price variation +/- 0.1%
            variation = current_price * random.uniform(-0.001, 0.001)
            current_price += variation
            
            fill_price = current_price
            total_value += qty * fill_price
            
            fills.append({
                'slice_num': i + 1,
                'quantity': qty,
                'price': round(fill_price, 2),
                'timestamp': (current_time + (interval * i)).isoformat(),
                'cumulative_filled': cum_qty
            })
            
        avg_price = total_value / quantity
        vwap_vs_twap = random.uniform(-0.02, 0.02) # Simulated performance vs VWAP
        
        return {
            'algorithm': 'TWAP',
            'fills': fills,
            'total_avg_price': round(avg_price, 2),
            'total_market_impact': round(random.uniform(0.01, 0.05), 2),
            'vwap_vs_twap': round(vwap_vs_twap, 4)
        }

class VWAPExecutor:
    def __init__(self):
        pass

    def execute(self, ticker, quantity, action, base_price, duration_minutes=60):
        slices = random.randint(6, 10)
        
        # U-shaped volume profile
        weights = []
        for i in range(slices):
            # Higher weights at start and end
            x = (i / (slices - 1)) * 2 - 1 # -1 to 1
            weights.append(x**2 + 0.2)
            
        total_weight = sum(weights)
        norm_weights = [w / total_weight for w in weights]
        
        fills = []
        cum_qty = 0
        current_time = datetime.now()
        interval = timedelta(minutes=duration_minutes / slices)
        
        total_value = 0
        current_price = base_price
        
        for i in range(slices):
            qty = int(quantity * norm_weights[i])
            if i == slices - 1:
                qty = quantity - cum_qty # ensure exact total
                
            cum_qty += qty
            
            variation = current_price * random.uniform(-0.001, 0.001)
            current_price += variation
            fill_price = current_price
            total_value += qty * fill_price
            
            fills.append({
                'slice_num': i + 1,
                'quantity': qty,
                'price': round(fill_price, 2),
                'timestamp': (current_time + (interval * i)).isoformat(),
                'cumulative_filled': cum_qty
            })
            
        avg_price = total_value / quantity
        
        return {
            'algorithm': 'VWAP',
            'fills': fills,
            'total_avg_price': round(avg_price, 2),
            'total_market_impact': round(random.uniform(0.01, 0.04), 2),
            'vwap_vs_twap': round(random.uniform(-0.01, 0.03), 4)
        }

class IcebergExecutor:
    def __init__(self):
        pass

    def execute(self, ticker, quantity, action, base_price, visible_pct=0.15):
        visible_qty = int(quantity * visible_pct)
        hidden_qty = quantity - visible_qty
        
        chunks = random.randint(4, 8)
        fills = []
        
        cum_qty = 0
        current_time = datetime.now()
        current_price = base_price
        total_value = 0
        
        # Add visible fill
        variation = current_price * random.uniform(-0.0005, 0.0005)
        current_price += variation
        total_value += visible_qty * current_price
        cum_qty += visible_qty
        
        fills.append({
            'slice_num': 1,
            'quantity': visible_qty,
            'price': round(current_price, 2),
            'timestamp': current_time.isoformat(),
            'cumulative_filled': cum_qty,
            'visibility': 'visible'
        })
        
        # Hidden fills
        hidden_slice_qty = hidden_qty // chunks
        for i in range(chunks):
            qty = hidden_slice_qty
            if i == chunks - 1:
                qty = quantity - cum_qty
                
            cum_qty += qty
            variation = current_price * random.uniform(-0.0015, 0.0015)
            current_price += variation
            total_value += qty * current_price
            
            interval = timedelta(seconds=random.randint(10, 60))
            current_time += interval
            
            fills.append({
                'slice_num': i + 2,
                'quantity': qty,
                'price': round(current_price, 2),
                'timestamp': current_time.isoformat(),
                'cumulative_filled': cum_qty,
                'visibility': 'hidden'
            })
            
        avg_price = total_value / quantity
        
        return {
            'algorithm': 'Iceberg',
            'fills': fills,
            'total_avg_price': round(avg_price, 2),
            'total_market_impact': round(random.uniform(0.005, 0.03), 2),
            'vwap_vs_twap': 0.0
        }
