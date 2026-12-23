"""
Batch Precompute Script for MRAFT.

Runs real MRAFTModel inference for popular tickers (designed to run via
GitHub Actions cron after market close) and writes results to:
  - Supabase Postgres (`cached_predictions` table) when configured
  - Upstash Redis (`predict:<TICKER>` with TTL) when configured
  - Local `saved_data/cached_predictions.json` fallback always
"""

import argparse
import logging
import os
import sys
from typing import List

# Ensure repo root is importable when invoked from scripts/
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import config
from api.inference import inference_pipeline
from api.storage import cache_client, storage_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 24 * 60 * 60  # 24 hours


def precompute(tickers: List[str], ttl_seconds: int = DEFAULT_TTL_SECONDS) -> int:
    logger.info(f"Storage backend: {storage_client.status()} | Cache backend: {cache_client.status()}")
    inference_pipeline.load_model()

    succeeded = 0
    for ticker in tickers:
        ticker = ticker.strip().upper()
        if not ticker:
            continue
        try:
            result = inference_pipeline.predict(ticker)
            result["source"] = "cron-precomputed"
            storage_client.upsert_cached_prediction(result)
            cache_client.set_json(f"predict:{ticker}", result, ttl_seconds=ttl_seconds)
            logger.info(
                f"  OK {ticker}: {result['signal']} "
                f"(conf={result['confidence']:.3f}, ret={result['predicted_return']:.4f})"
            )
            succeeded += 1
        except Exception as e:
            logger.warning(f"  SKIP {ticker}: {e}")

    logger.info(f"Precompute finished: {succeeded}/{len(tickers)} tickers updated.")
    return succeeded


def main():
    parser = argparse.ArgumentParser(description="Precompute MRAFT predictions for popular tickers")
    parser.add_argument(
        "--tickers",
        type=str,
        default=",".join(config.STOCK_TICKERS),
        help="Comma-separated list of tickers to precompute",
    )
    parser.add_argument(
        "--ttl",
        type=int,
        default=DEFAULT_TTL_SECONDS,
        help="Redis cache TTL in seconds (default: 86400)",
    )
    args = parser.parse_args()
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    count = precompute(tickers, ttl_seconds=args.ttl)
    if count == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
