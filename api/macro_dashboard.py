import yfinance as yf
import random
from datetime import datetime, timedelta

class MacroDashboard:
    def __init__(self):
        pass

    def get_macro_data(self):
        try:
            # Attempt to fetch real data
            vix = yf.download('^VIX', period='1d', progress=False)['Close'].iloc[-1]
            dxy = yf.download('DX-Y.NYB', period='1d', progress=False)['Close'].iloc[-1]
            yield_10y = yf.download('^TNX', period='1d', progress=False)['Close'].iloc[-1]
        except Exception:
            # Fallback
            vix = random.uniform(12.0, 35.0)
            dxy = random.uniform(100.0, 107.0)
            yield_10y = random.uniform(3.5, 5.0)
            
        vix = float(vix)
        dxy = float(dxy)
        yield_10y = float(yield_10y)

        if vix > 30: vix_status = 'Extreme'
        elif vix > 20: vix_status = 'Elevated'
        elif vix > 15: vix_status = 'Moderate'
        else: vix_status = 'Low'
        
        # Simulate DXY trend
        dxy_trend = random.choice(['Strengthening', 'Weakening', 'Stable'])
        
        # Simulate Yield curve
        yield_curve_status = random.choice(['Normal', 'Flat', 'Inverted'])
        
        # Regime logic
        if vix < 18 and yield_curve_status != 'Inverted' and dxy_trend != 'Strengthening':
            regime = 'Risk-On'
            rec = 'Aggressive'
            alloc = {'equities_pct': 70, 'bonds_pct': 20, 'commodities_pct': 5, 'cash_pct': 5}
        elif vix > 25 or yield_curve_status == 'Inverted':
            regime = 'Risk-Off'
            rec = 'Defensive'
            alloc = {'equities_pct': 40, 'bonds_pct': 40, 'commodities_pct': 10, 'cash_pct': 10}
        else:
            regime = 'Transitioning'
            rec = 'Moderate'
            alloc = {'equities_pct': 55, 'bonds_pct': 30, 'commodities_pct': 5, 'cash_pct': 10}
            
        return {
            'vix_level': round(vix, 2),
            'vix_status': vix_status,
            'dxy_value': round(dxy, 2),
            'dxy_trend': dxy_trend,
            'yield_10y': round(yield_10y, 3),
            'yield_curve_status': yield_curve_status,
            'market_regime': regime,
            'strategy_recommendation': rec,
            'strategy_allocation': alloc
        }

    def get_regime_timeline(self):
        timeline = []
        curr_date = datetime.now()
        
        regimes = ['Risk-On', 'Transitioning', 'Risk-Off']
        
        for i in range(12):
            date_str = (curr_date - timedelta(days=i*30)).strftime('%Y-%m')
            
            # Create a smooth transition
            base_idx = int(abs((i % 6) - 3))
            if base_idx >= len(regimes): base_idx = 1
            
            r = regimes[base_idx]
            v = random.uniform(12, 18) if r == 'Risk-On' else (random.uniform(20, 35) if r == 'Risk-Off' else random.uniform(15, 22))
            ret = random.uniform(0.01, 0.05) if r == 'Risk-On' else (random.uniform(-0.05, 0) if r == 'Risk-Off' else random.uniform(-0.02, 0.02))
            
            timeline.append({
                'month': date_str,
                'regime': r,
                'vix_avg': round(v, 2),
                'return_pct': round(ret, 4)
            })
            
        timeline.reverse()
        return timeline
