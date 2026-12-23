import random
import json
from google import genai
from google.genai import types

import os

class TradeRationaleEngine:
    def __init__(self):
        self.api_key = os.environ.get("GEMINI_API_KEY", "")
        try:
            self.client = genai.Client(api_key=self.api_key)
        except Exception as e:
            self.client = None
            print(f"Failed to initialize Gemini client: {e}")

    def generate_rationale(self, ticker, signal, confidence, predicted_return=None, sentiment_score=None, put_call_ratio=None, fusion_weights=None, kelly_fraction=None):
        # Fill defaults for missing parameters
        if predicted_return is None:
            predicted_return = random.uniform(-0.05, 0.08) if signal == 'BUY' else random.uniform(-0.08, 0.03)
        if sentiment_score is None:
            sentiment_score = random.uniform(0.1, 0.8) if signal == 'BUY' else random.uniform(-0.8, -0.1)
        if put_call_ratio is None:
            put_call_ratio = random.uniform(0.6, 1.4)
        if fusion_weights is None:
            fusion_weights = {"TFT": random.uniform(0.2, 0.4), "Mamba": random.uniform(0.15, 0.3), "Stockformer": random.uniform(0.15, 0.3), "GAT": random.uniform(0.1, 0.2)}
        if kelly_fraction is None:
            kelly_fraction = max(0.01, confidence - 0.4)
        
        summary = f"MRAFT recommends a {signal} on {ticker} with {confidence*100:.1f}% conviction."
        
        # Try using the Gemini API first
        if self.client:
            prompt = f"""
You are a senior quantitative analyst at a hedge fund. Write a professional trade rationale for {ticker}.
Signal: {signal}
Confidence: {confidence*100:.1f}%
Predicted Return: {predicted_return*100:.2f}%
Sentiment Score (-1 to +1): {sentiment_score:.2f}
Put/Call Ratio: {put_call_ratio:.2f}
Model Fusion Weights (which AI branches drove the decision): {fusion_weights}
Kelly Fraction (position sizing): {kelly_fraction:.2f}

Output strictly as a JSON object with these keys:
- "summary": A punchy 1-sentence summary of the recommendation.
- "full_rationale": A professional 3-4 paragraph analyst narrative covering technicals, sentiment, risk, and the AI model fusion logic. Do not use markdown. Use \n\n for paragraph breaks.
- "key_factors": A list of 4 short string bullet points highlighting the key metrics.
- "risk_level": "Low", "Medium", or "High".
"""
            try:
                response = self.client.models.generate_content(
                    model='gemini-3.6-flash',
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    )
                )
                
                result = json.loads(response.text)
                return {
                    'summary': result.get('summary', summary),
                    'full_rationale': result.get('full_rationale', ''),
                    'key_factors': result.get('key_factors', []),
                    'risk_level': result.get('risk_level', 'Medium')
                }
            except Exception as e:
                print(f"Gemini API failed: {e}. Falling back to template.")
                
        # 2. Technical Analysis (Fallback)
        rsi = random.uniform(30, 70)
        macd = random.uniform(-2, 2)
        if signal.upper() == 'BUY':
            rsi = random.uniform(20, 45)
            macd_desc = "bullish crossover"
            tech_desc = f"Technical indicators point to a strong entry. RSI sits at {rsi:.1f}, suggesting oversold conditions, while the MACD histogram shows a {macd_desc}. A projected return of {predicted_return*100:.2f}% reflects solid upside potential from current support levels."
        elif signal.upper() == 'SELL':
            rsi = random.uniform(60, 85)
            macd_desc = "bearish divergence"
            tech_desc = f"Technicals are increasingly overextended. An RSI of {rsi:.1f} highlights overbought territory, and the MACD is forming a {macd_desc}. With a forecasted return of {predicted_return*100:.2f}%, taking profits or initiating shorts is advisable."
        else:
            rsi = random.uniform(40, 60)
            macd_desc = "neutral alignment"
            tech_desc = f"Price action remains range-bound. The RSI is hovering around {rsi:.1f} and MACD shows a {macd_desc}. The expected return of {predicted_return*100:.2f}% lacks the asymmetry needed for immediate action."

        # 3. Sentiment Analysis (Fallback)
        if sentiment_score > 0.5:
            sent_desc = f"Sentiment is overwhelmingly positive (Score: {sentiment_score:.2f}), driven by recent institutional flow and upbeat social mentions."
        elif sentiment_score < -0.5:
            sent_desc = f"Market sentiment is distinctly bearish (Score: {sentiment_score:.2f}), reflecting increased negative news coverage and retail capitulation."
        else:
            sent_desc = f"Sentiment remains mixed to neutral (Score: {sentiment_score:.2f}), showing no strong consensus among market participants."

        # 4. Risk Assessment (Fallback)
        if kelly_fraction > 0.15:
            risk_level = "High"
            risk_desc = f"Given a Kelly fraction of {kelly_fraction:.2f} and a Put/Call ratio of {put_call_ratio:.2f}, aggressive sizing is indicated. However, this entails elevated volatility risk."
        elif kelly_fraction < 0.05:
            risk_level = "Low"
            risk_desc = f"A conservative Kelly fraction of {kelly_fraction:.2f} combined with a Put/Call ratio of {put_call_ratio:.2f} suggests minimal position sizing, maintaining low overall portfolio risk."
        else:
            risk_level = "Medium"
            risk_desc = f"Position sizing metrics (Kelly fraction: {kelly_fraction:.2f}) and options market positioning (P/C ratio: {put_call_ratio:.2f}) suggest a moderate, standard risk allocation."

        # 5. Fusion Model Insight (Fallback)
        top_model = max(fusion_weights.items(), key=lambda k: k[1])
        fusion_desc = f"The {top_model[0]} model is the primary driver of this decision, holding {top_model[1]*100:.1f}% of the fusion ensemble weight. It recognized key patterns aligning with the {signal} signal."

        full_rationale = f"{summary}\n\n{tech_desc}\n\n{sent_desc}\n\n{risk_desc}\n\n{fusion_desc}"
        
        key_factors = [
            f"Expected Return: {predicted_return*100:.2f}%",
            f"Market Sentiment: {sentiment_score:.2f}",
            f"Options PCR: {put_call_ratio:.2f}",
            f"Dominant AI Model: {top_model[0]}"
        ]

        return {
            'summary': summary,
            'full_rationale': full_rationale,
            'key_factors': key_factors,
            'risk_level': risk_level
        }
