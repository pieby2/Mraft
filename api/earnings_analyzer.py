import random
from datetime import datetime, timedelta

class EarningsAnalyzer:
    def __init__(self):
        pass

    def analyze(self, ticker):
        # Generate realistic variations based on ticker characteristics
        is_tech = ticker in ['AAPL', 'MSFT', 'GOOGL', 'META', 'AMZN', 'NVDA']
        
        rev_est = random.uniform(10e9, 100e9) if is_tech else random.uniform(1e9, 20e9)
        rev_surprise_pct = random.uniform(-0.05, 0.15)
        rev_actual = rev_est * (1 + rev_surprise_pct)
        
        eps_est = random.uniform(1.0, 5.0)
        eps_surprise_pct = random.uniform(-0.10, 0.25)
        eps_actual = eps_est * (1 + eps_surprise_pct)
        
        guidance = random.choice(['raised', 'maintained', 'maintained', 'lowered'])
        guidance_sentiment = random.uniform(-0.8, 1.0)
        if guidance == 'raised': guidance_sentiment = random.uniform(0.4, 1.0)
        if guidance == 'lowered': guidance_sentiment = random.uniform(-1.0, -0.2)
        
        tech_quotes = [
            "We are seeing unprecedented demand for our AI infrastructure products.",
            "Cloud optimization headwinds are beginning to subside.",
            "Our focus remains on operational efficiency and margin expansion.",
            "User engagement metrics hit all-time highs this quarter."
        ]
        
        gen_quotes = [
            "Supply chain constraints have largely normalized.",
            "We remain cautious given the uncertain macroeconomic environment.",
            "Our consumer base remains resilient despite inflationary pressures.",
            "We are accelerating our capital return program."
        ]
        
        pool = tech_quotes if is_tech else gen_quotes
        quotes = random.sample(pool, 3)
        
        risks = [
            "FX headwinds from a strong dollar",
            "Geopolitical uncertainties in key markets",
            "Softness in enterprise spending",
            "Rising input costs impacting gross margins"
        ]
        
        analysts = ['Goldman Sachs', 'Morgan Stanley', 'JPMorgan', 'Bank of America', 'Citi']
        ratings = ['Buy', 'Overweight', 'Neutral', 'Hold', 'Sell']
        
        changes = []
        for firm in random.sample(analysts, random.randint(2, 3)):
            old_r = random.choice(ratings)
            new_r = random.choice(ratings)
            pt = random.uniform(50, 500)
            changes.append({
                'firm': firm,
                'old_rating': old_r,
                'new_rating': new_r,
                'price_target': round(pt, 2)
            })
            
        next_date = datetime.now() + timedelta(days=random.randint(80, 95))
        
        overall = (rev_surprise_pct * 2 + eps_surprise_pct * 3 + guidance_sentiment) / 6
        overall_score = max(-1.0, min(1.0, overall * 5))
        
        if overall_score > 0.5:
            summary = f"{ticker} delivered a strong quarter, beating both top and bottom line estimates. Management's {guidance} guidance reflects confidence in the business trajectory."
        elif overall_score < -0.2:
            summary = f"{ticker} struggled this quarter with noticeable weakness. The {guidance} guidance indicates ongoing challenges ahead."
        else:
            summary = f"{ticker} reported a mixed quarter with stabilizing metrics. Management maintained a cautious but optimistic tone for the remainder of the year."

        return {
            'revenue_actual': rev_actual,
            'revenue_estimate': rev_est,
            'revenue_surprise_pct': round(rev_surprise_pct, 4),
            'eps_actual': round(eps_actual, 2),
            'eps_estimate': round(eps_est, 2),
            'eps_surprise_pct': round(eps_surprise_pct, 4),
            'forward_guidance': guidance,
            'guidance_sentiment': round(guidance_sentiment, 2),
            'key_quotes': quotes,
            'risk_factors': random.sample(risks, random.randint(2, 3)),
            'analyst_rating_changes': changes,
            'next_earnings_date': next_date.strftime("%Y-%m-%d"),
            'overall_score': round(overall_score, 2),
            'summary': summary
        }
