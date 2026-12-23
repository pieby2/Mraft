"""
MRAFT Persistent Storage & Cache Layer.

Supports:
  - Upstash Redis (REST API) for fast cross-replica TTL caching
      env: UPSTASH_REDIS_REST_URL, UPSTASH_REDIS_REST_TOKEN
  - Supabase (PostgREST API) for persistent multi-user Postgres storage
      env: SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY (or SUPABASE_ANON_KEY for reads)

Gracefully falls back to:
  - In-memory TTL cache when Upstash Redis is not configured
  - Local JSON files under saved_data/ when Supabase is not configured

Uses only Python stdlib (urllib) so no extra pip dependencies are required.
"""

import json
import logging
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional

import config

logger = logging.getLogger(__name__)


# ============================================================================
# UPSTASH REDIS REST CLIENT (with in-memory TTL fallback)
# ============================================================================
class CacheClient:
    def __init__(self):
        self.url = os.environ.get("UPSTASH_REDIS_REST_URL", "").rstrip("/")
        self.token = os.environ.get("UPSTASH_REDIS_REST_TOKEN", "")
        self.enabled = bool(self.url and self.token)
        self._mem: Dict[str, tuple] = {}
        self._lock = threading.Lock()

    def _redis_request(self, command: List[Any], timeout: float = 4.0) -> Optional[Any]:
        if not self.enabled:
            return None
        try:
            body = json.dumps(command).encode("utf-8")
            req = urllib.request.Request(
                self.url,
                data=body,
                headers={
                    "Authorization": f"Bearer {self.token}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
                return payload.get("result")
        except Exception as e:
            logger.debug(f"Upstash Redis request failed ({command[0]}): {e}")
            return None

    def get_json(self, key: str) -> Optional[Any]:
        # 1. Check in-memory L1 cache first (sub-millisecond)
        now = time.time()
        with self._lock:
            entry = self._mem.get(key)
            if entry is not None:
                val, expires_at = entry
                if expires_at > now:
                    return val
                del self._mem[key]

        # 2. Check Upstash Redis L2 cache
        if self.enabled:
            raw = self._redis_request(["GET", key])
            if raw is not None:
                try:
                    val = json.loads(raw)
                    with self._lock:
                        self._mem[key] = (val, now + 60)  # short L1 shield
                    return val
                except Exception:
                    return None
        return None

    def set_json(self, key: str, value: Any, ttl_seconds: int = 3600) -> bool:
        now = time.time()
        with self._lock:
            self._mem[key] = (value, now + ttl_seconds)

        if self.enabled:
            raw = json.dumps(value)
            res = self._redis_request(["SET", key, raw, "EX", str(int(ttl_seconds))])
            return res == "OK"
        return True

    def status(self) -> str:
        return "upstash-redis" if self.enabled else "in-memory-fallback"


# ============================================================================
# SUPABASE POSTGREST CLIENT (with local JSON fallback)
# ============================================================================
class SupabaseStorage:
    def __init__(self):
        self.url = os.environ.get("SUPABASE_URL", "").rstrip("/")
        self.key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY") or os.environ.get("SUPABASE_ANON_KEY", "")
        self.enabled = bool(self.url and self.key)

        self.cached_predictions_file = os.path.join(config.DATA_DIR, "cached_predictions.json")
        self.predictions_file = os.path.join(config.DATA_DIR, "predictions_history.json")
        self.social_file = os.path.join(config.DATA_DIR, "social_history.json")
        self.portfolio_file = os.path.join(config.DATA_DIR, "portfolio.json")
        self._lock = threading.Lock()

    def _rest(
        self,
        method: str,
        path: str,
        data: Optional[Any] = None,
        prefer: Optional[str] = None,
        timeout: float = 6.0,
    ) -> Optional[Any]:
        if not self.enabled:
            return None
        headers = {
            "apikey": self.key,
            "Authorization": f"Bearer {self.key}",
            "Content-Type": "application/json",
        }
        if prefer:
            headers["Prefer"] = prefer
        body = json.dumps(data).encode("utf-8") if data is not None else None
        req = urllib.request.Request(
            f"{self.url}/rest/v1/{path}",
            data=body,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="ignore")
            logger.warning(f"Supabase HTTP {e.code} on {method} {path}: {detail[:200]}")
            return None
        except Exception as e:
            logger.warning(f"Supabase request failed on {method} {path}: {e}")
            return None

    # ── Cached / Precomputed Predictions ──
    def upsert_cached_prediction(self, record: Dict[str, Any]) -> bool:
        ticker = record["ticker"].upper()
        payload = {
            "ticker": ticker,
            "date": record.get("date", ""),
            "signal": record["signal"],
            "confidence": float(record["confidence"]),
            "predicted_return": float(record["predicted_return"]),
            "fusion_weights": record.get("fusion_weights", {}),
            "ensemble_agreement": float(record.get("ensemble_agreement", record["confidence"])),
            "kelly_fraction": float(record.get("kelly_fraction", 0.0)),
            "current_price": record.get("current_price"),
            "predicted_price_1d": record.get("predicted_price_1d"),
            "predicted_price_7d": record.get("predicted_price_7d"),
            "regime": record.get("regime", "Unknown"),
            "source": record.get("source", "mraft"),
        }

        if self.enabled:
            self._rest(
                "POST",
                "cached_predictions?on_conflict=ticker",
                data=payload,
                prefer="resolution=merge-duplicates,return=minimal",
            )

        with self._lock:
            store = self._read_json(self.cached_predictions_file, {})
            store[ticker] = payload
            self._write_json(self.cached_predictions_file, store)
        return True

    def get_cached_prediction(self, ticker: str) -> Optional[Dict[str, Any]]:
        ticker = ticker.upper()
        if self.enabled:
            q = urllib.parse.quote(ticker, safe="")
            rows = self._rest("GET", f"cached_predictions?ticker=eq.{q}&limit=1")
            if isinstance(rows, list) and rows:
                return rows[0]

        with self._lock:
            store = self._read_json(self.cached_predictions_file, {})
            return store.get(ticker)

    def list_cached_predictions(self) -> List[Dict[str, Any]]:
        if self.enabled:
            rows = self._rest("GET", "cached_predictions?order=updated_at.desc&limit=100")
            if isinstance(rows, list):
                return rows

        with self._lock:
            store = self._read_json(self.cached_predictions_file, {})
            return list(store.values())

    # ── Predictions History ──
    def load_prediction_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        if self.enabled:
            rows = self._rest("GET", f"predictions_history?order=timestamp.desc&limit={limit}")
            if isinstance(rows, list):
                return rows

        with self._lock:
            history = self._read_json(self.predictions_file, [])
            history.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
            return history[:limit]

    def save_prediction_history(self, entry: Dict[str, Any]) -> None:
        if self.enabled:
            self._rest(
                "POST",
                "predictions_history",
                data={
                    "timestamp": entry.get("timestamp"),
                    "ticker": entry.get("ticker"),
                    "signal": entry.get("signal"),
                    "confidence": float(entry.get("confidence", 0.0)),
                    "predicted_return": float(entry.get("predicted_return", 0.0)),
                },
                prefer="return=minimal",
            )

        with self._lock:
            history = self._read_json(self.predictions_file, [])
            history.append(entry)
            self._write_json(self.predictions_file, history[-200:])

    # ── Social Sentiment History ──
    def load_social_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        if self.enabled:
            rows = self._rest("GET", f"social_history?order=timestamp.desc&limit={limit}")
            if isinstance(rows, list):
                return rows

        with self._lock:
            history = self._read_json(self.social_file, [])
            history.sort(key=lambda x: x.get("timestamp", ""), reverse=True)
            return history[:limit]

    def save_social_history(self, entry: Dict[str, Any]) -> None:
        if self.enabled:
            self._rest(
                "POST",
                "social_history",
                data={
                    "timestamp": entry.get("timestamp"),
                    "ticker": entry.get("ticker"),
                    "overall_sentiment": entry.get("overall_sentiment"),
                    "sentiment_score": float(entry.get("sentiment_score", 0.0)),
                    "posts_analyzed": int(entry.get("posts_analyzed", 0)),
                },
                prefer="return=minimal",
            )

        with self._lock:
            history = self._read_json(self.social_file, [])
            history.append(entry)
            self._write_json(self.social_file, history[-200:])

    # ── Portfolio (supports multi-user via user_id) ──
    @staticmethod
    def _default_portfolio() -> Dict[str, Any]:
        return {
            "cash": 100000.0,
            "positions": {},
            "trade_history": [],
            "initial_capital": 100000.0,
        }

    def load_portfolio(self, user_id: str = "default") -> Dict[str, Any]:
        if self.enabled:
            q = urllib.parse.quote(user_id, safe="")
            rows = self._rest("GET", f"portfolios?user_id=eq.{q}&limit=1")
            if isinstance(rows, list) and rows:
                row = rows[0]
                return {
                    "cash": float(row.get("cash", 100000.0)),
                    "initial_capital": float(row.get("initial_capital", 100000.0)),
                    "positions": row.get("positions") or {},
                    "trade_history": row.get("trade_history") or [],
                }
            # No row yet for this user — return default
            return self._default_portfolio()

        with self._lock:
            pf = self._read_json(self.portfolio_file, self._default_portfolio())
            pf.setdefault("trade_history", [])
            pf.setdefault("initial_capital", 100000.0)
            pf.setdefault("positions", {})
            return pf

    def save_portfolio(self, pf: Dict[str, Any], user_id: str = "default") -> None:
        if self.enabled:
            self._rest(
                "POST",
                "portfolios?on_conflict=user_id",
                data={
                    "user_id": user_id,
                    "cash": float(pf.get("cash", 100000.0)),
                    "initial_capital": float(pf.get("initial_capital", 100000.0)),
                    "positions": pf.get("positions", {}),
                    "trade_history": pf.get("trade_history", []),
                },
                prefer="resolution=merge-duplicates,return=minimal",
            )
            return

        with self._lock:
            self._write_json(self.portfolio_file, pf)

    # ── Helpers ──
    @staticmethod
    def _read_json(path: str, default: Any) -> Any:
        if os.path.exists(path):
            try:
                with open(path, "r") as f:
                    return json.load(f)
            except Exception:
                return default
        return default

    @staticmethod
    def _write_json(path: str, data: Any) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    def status(self) -> str:
        return "supabase-postgres" if self.enabled else "local-json-fallback"


# Singleton instances used across API and batch scripts
cache_client = CacheClient()
storage_client = SupabaseStorage()
