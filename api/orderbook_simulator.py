import random

class OrderBookSimulator:
    def __init__(self):
        pass

    def generate(self, ticker, current_price, volatility=0.02):
        spread_pct = random.uniform(0.0001, volatility * 0.1)
        spread = current_price * spread_pct
        midpoint = current_price
        
        best_bid = midpoint - (spread / 2)
        best_ask = midpoint + (spread / 2)
        
        bids = []
        asks = []
        
        bid_total_volume = 0
        ask_total_volume = 0
        
        whale_detected = random.random() < 0.20
        whale_side = random.choice(['bid', 'ask']) if whale_detected else None
        whale_level = random.randint(1, 9) if whale_detected else -1
        
        for i in range(10):
            # Bids (decreasing price)
            bid_price = best_bid - (i * spread * random.uniform(0.8, 1.5))
            bid_qty = int(random.lognormvariate(4 - i*0.2, 1) * 100)
            if whale_side == 'bid' and i == whale_level:
                bid_qty *= 10
                
            bid_orders = max(1, bid_qty // random.randint(50, 200))
            bid_total_volume += bid_qty
            bids.append({
                'price': round(bid_price, 2),
                'quantity': bid_qty,
                'num_orders': bid_orders,
                'total_value': round(bid_price * bid_qty, 2)
            })
            
            # Asks (increasing price)
            ask_price = best_ask + (i * spread * random.uniform(0.8, 1.5))
            ask_qty = int(random.lognormvariate(4 - i*0.2, 1) * 100)
            if whale_side == 'ask' and i == whale_level:
                ask_qty *= 10
                
            ask_orders = max(1, ask_qty // random.randint(50, 200))
            ask_total_volume += ask_qty
            asks.append({
                'price': round(ask_price, 2),
                'quantity': ask_qty,
                'num_orders': ask_orders,
                'total_value': round(ask_price * ask_qty, 2)
            })
            
        imbalance_ratio = bid_total_volume / (bid_total_volume + ask_total_volume)
        
        return {
            'bids': bids,
            'asks': asks,
            'spread': round(spread, 4),
            'spread_pct': round(spread_pct, 6),
            'midpoint': round(midpoint, 2),
            'bid_total_volume': bid_total_volume,
            'ask_total_volume': ask_total_volume,
            'imbalance_ratio': round(imbalance_ratio, 3),
            'whale_detected': whale_detected,
            'whale_side': whale_side
        }
