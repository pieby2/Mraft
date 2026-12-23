import pandas as pd
import numpy as np
from typing import List, Dict, Any
import urllib.parse
try:
    import feedparser
except ImportError:
    pass # Handled in requirements

try:
    from transformers import pipeline
except ImportError:
    pass

class SentimentAnalyzer:
    """
    Scrapes financial news and computes sentiment using FinBERT.
    """
    def __init__(self, model_name: str = "ProsusAI/finbert"):
        # We only initialize the pipeline when needed to save memory
        self.model_name = model_name
        self._nlp_pipeline = None
        
    @property
    def nlp(self):
        if self._nlp_pipeline is None:
            print(f"Loading FinBERT model ({self.model_name})...")
            self._nlp_pipeline = pipeline("sentiment-analysis", model=self.model_name)
        return self._nlp_pipeline

    def scrape_news(self, ticker: str, n_articles: int = 20) -> List[str]:
        """
        Scrapes recent news headlines for a ticker using Google News RSS.
        """
        # Clean ticker for search (e.g., RELIANCE.NS -> RELIANCE)
        search_query = ticker.split('.')[0] + " stock news"
        encoded_query = urllib.parse.quote(search_query)
        url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"
        
        try:
            feed = feedparser.parse(url)
            headlines = [entry.title for entry in feed.entries[:n_articles]]
            return headlines
        except Exception as e:
            print(f"Failed to fetch news for {ticker}: {e}")
            return []

    def compute_sentiment(self, headlines: List[str]) -> List[Dict[str, Any]]:
        """
        Runs FinBERT on a list of headlines.
        Returns list of dicts: {'label': 'positive'/'negative'/'neutral', 'score': float}
        """
        if not headlines:
            return []
            
        try:
            results = self.nlp(headlines)
            return results
        except Exception as e:
            print(f"Failed to compute sentiment: {e}")
            return []

    def get_sentiment_features(self, ticker: str) -> Dict[str, float]:
        """
        Returns aggregated sentiment features for the model.
        """
        headlines = self.scrape_news(ticker)
        if not headlines:
            return {
                'sentiment_mean': 0.0,
                'sentiment_std': 0.0,
                'bullish_ratio': 0.0,
                'bearish_ratio': 0.0,
                'news_volume': 0.0
            }
            
        sentiments = self.compute_sentiment(headlines)
        
        # Convert labels to numerical scores (positive: 1, negative: -1, neutral: 0)
        scores = []
        bullish_count = 0
        bearish_count = 0
        
        for s in sentiments:
            label = s['label'].lower()
            conf = s['score']
            if label == 'positive':
                scores.append(conf)
                bullish_count += 1
            elif label == 'negative':
                scores.append(-conf)
                bearish_count += 1
            else:
                scores.append(0.0)
                
        if not scores:
            return {
                'sentiment_mean': 0.0,
                'sentiment_std': 0.0,
                'bullish_ratio': 0.0,
                'bearish_ratio': 0.0,
                'news_volume': float(len(headlines))
            }
            
        total = len(sentiments)
        return {
            'sentiment_mean': float(np.mean(scores)),
            'sentiment_std': float(np.std(scores)),
            'bullish_ratio': bullish_count / total,
            'bearish_ratio': bearish_count / total,
            'news_volume': float(total)
        }
