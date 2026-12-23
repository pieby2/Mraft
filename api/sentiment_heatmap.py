import random

class SentimentHeatmapEngine:
    def __init__(self):
        self.default_tickers = ['AAPL', 'TSLA', 'NVDA', 'GOOGL', 'MSFT', 'AMZN', 'META', 'RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'BTC-USD', 'ETH-USD']

    def generate_heatmap(self, tickers_list=None):
        tickers = tickers_list if tickers_list else self.default_tickers
        results = []
        for ticker in tickers:
            score = random.uniform(-1, 1)
            volume = int(random.uniform(1000, 500000))
            
            if score > 0.6: label = 'Very Bullish'
            elif score > 0.2: label = 'Bullish'
            elif score > -0.2: label = 'Neutral'
            elif score > -0.6: label = 'Bearish'
            else: label = 'Very Bearish'
            
            results.append({
                'ticker': ticker,
                'sentiment': round(score, 3),
                'volume': volume,
                'label': label
            })
        return results

    def compute_fear_greed_index(self):
        # 0 = Extreme Fear, 100 = Extreme Greed
        market_momentum = random.uniform(20, 80)
        social_volume = random.uniform(30, 90)
        put_call_ratio_score = random.uniform(10, 70)
        volatility_index_score = random.uniform(10, 80)
        
        score = int((market_momentum + social_volume + put_call_ratio_score + volatility_index_score) / 4)
        
        if score > 75: label = 'Extreme Greed'
        elif score > 55: label = 'Greed'
        elif score > 45: label = 'Neutral'
        elif score > 25: label = 'Fear'
        else: label = 'Extreme Fear'
        
        return {
            'score': score,
            'label': label,
            'factors': {
                'market_momentum': round(market_momentum, 1),
                'social_volume': round(social_volume, 1),
                'put_call_ratio': round(put_call_ratio_score, 1),
                'volatility': round(volatility_index_score, 1)
            }
        }

    def get_trending_tickers(self):
        tickers = random.sample(self.default_tickers, k=random.randint(5, 8))
        trending = []
        for t in tickers:
            momentum = random.uniform(-100, 100)
            direction = 'up' if momentum > 0 else 'down'
            mentions = int(random.uniform(5000, 100000))
            trending.append({
                'ticker': t,
                'momentum': round(momentum, 1),
                'direction': direction,
                'mentions_24h': mentions
            })
            
        trending.sort(key=lambda x: abs(x['momentum']), reverse=True)
        return trending
