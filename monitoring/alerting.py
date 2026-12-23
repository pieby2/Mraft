import os
import requests
from typing import Dict, Any
import config

class TelegramAlertBot:
    """
    Sends alerts and reports via Telegram Bot API.
    """
    def __init__(self, bot_token: str = None, chat_id: str = None):
        self.bot_token = bot_token or getattr(config, 'TELEGRAM_BOT_TOKEN', os.environ.get('TELEGRAM_BOT_TOKEN'))
        self.chat_id = chat_id or getattr(config, 'TELEGRAM_CHAT_ID', os.environ.get('TELEGRAM_CHAT_ID'))
        self.api_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        
    def _send_message(self, text: str) -> bool:
        """Helper to send a message."""
        if not self.bot_token or not self.chat_id:
            print("Telegram credentials not configured. Skipping alert.")
            return False
            
        payload = {
            'chat_id': self.chat_id,
            'text': text,
            'parse_mode': 'Markdown'
        }
        try:
            response = requests.post(self.api_url, json=payload, timeout=10)
            return response.status_code == 200
        except Exception as e:
            print(f"Failed to send Telegram alert: {e}")
            return False

    def send_daily_signals(self, predictions: Dict[str, Any]):
        """
        Sends formatted daily prediction signals.
        predictions dict example: {'ticker': 'RELIANCE.NS', 'signal': 'BUY', 'confidence': 0.87, 'price': 2450}
        """
        ticker = predictions.get('ticker', 'UNKNOWN')
        signal = predictions.get('signal', 'HOLD')
        confidence = predictions.get('confidence', 0.0)
        price = predictions.get('price', 'N/A')
        
        emoji = "📈" if signal == "BUY" else "📉" if signal == "SELL" else "⏸️"
        
        message = (
            f"🤖 *MRAFT Daily Signal*\n\n"
            f"{emoji} *Signal:* {signal}\n"
            f"🏢 *Ticker:* {ticker}\n"
            f"💵 *Price:* ₹{price}\n"
            f"🎯 *Confidence:* {confidence:.1%}\n"
        )
        return self._send_message(message)

    def send_drift_alert(self, drift_report_path: str):
        """Alerts if model drift is detected."""
        message = (
            f"⚠️ *MRAFT Drift Alert* ⚠️\n\n"
            f"Data or target drift has been detected in the latest pipeline run.\n"
            f"Please check the drift report at: `{drift_report_path}`\n\n"
            f"Retraining may be required."
        )
        return self._send_message(message)

    def send_performance_update(self, metrics: Dict[str, float]):
        """Weekly P&L summary."""
        cagr = metrics.get('cagr', 0.0)
        sharpe = metrics.get('sharpe', 0.0)
        
        message = (
            f"📊 *MRAFT Weekly Performance*\n\n"
            f"📈 *CAGR:* {cagr:.2%}\n"
            f"⚖️ *Sharpe Ratio:* {sharpe:.2f}\n"
        )
        return self._send_message(message)
