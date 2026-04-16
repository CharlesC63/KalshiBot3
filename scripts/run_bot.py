#!/usr/bin/env python3
"""
KalshiBot 3.0 — Main Entry Point.

Usage:
    python scripts/run_bot.py --dry-run --stations KJFK,KORD

Flags:
    --dry-run       Paper trading mode (default: True). All orders logged but not executed.
    --stations      Comma-separated ICAO codes to trade. Default: all configured stations.
    --log-level     Override LOG_LEVEL from .env (DEBUG, INFO, WARNING, ERROR).
"""

from __future__ import annotations

import argparse
import asyncio
import signal
import sys
from pathlib import Path

from loguru import logger

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KalshiBot 3.0 — Weather Prediction Trading")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Paper trading mode (default: True)",
    )
    parser.add_argument(
        "--no-dry-run",
        action="store_true",
        default=False,
        help="Live trading mode — use with extreme caution",
    )
    parser.add_argument(
        "--stations",
        type=str,
        default=None,
        help="Comma-separated station ICAO codes",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        help="Override log level (DEBUG, INFO, WARNING, ERROR)",
    )
    return parser.parse_args()


def setup_logging(level: str) -> None:
    """Configure loguru with structured output."""
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> — "
        "<level>{message}</level>",
    )
    logger.add(
        "logs/kalshibot_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="1 day",
        retention="30 days",
        compression="gz",
    )


def load_stations(station_filter: str | None = None) -> list[str]:
    """Load station ICAO codes from config YAML."""
    import yaml

    config_path = Path(__file__).resolve().parent.parent / "config" / "stations.yaml"
    with open(config_path) as f:
        data = yaml.safe_load(f)

    stations = list(data["stations"].keys())
    if station_filter:
        codes = [s.strip().upper() for s in station_filter.split(",")]
        stations = [s for s in stations if s in codes]

    return stations


def main() -> None:
    args = parse_args()

    dry_run = not args.no_dry_run
    log_level = args.log_level or settings.LOG_LEVEL

    setup_logging(log_level)

    # Ensure logs directory exists
    Path("logs").mkdir(exist_ok=True)

    logger.info("=" * 60)
    logger.info("KalshiBot 3.0 Starting")
    logger.info(f"  Mode: {'DRY RUN (paper trading)' if dry_run else 'LIVE TRADING'}")
    logger.info(f"  Log level: {log_level}")
    logger.info(f"  Kelly fraction: {settings.KELLY_FRACTION}")
    logger.info(f"  Min edge: {settings.MIN_EDGE_PCT * 100:.1f}c")
    logger.info(f"  Max risk per trade: {settings.MAX_PORTFOLIO_RISK_PCT * 100:.1f}%")
    logger.info("=" * 60)

    if not dry_run:
        logger.warning("LIVE TRADING MODE — Real money at risk!")
        if not settings.KALSHI_API_KEY:
            logger.error("KALSHI_API_KEY not set. Cannot run in live mode.")
            sys.exit(1)

    stations = load_stations(args.stations)
    logger.info(f"Stations: {stations}")

    # Start Prometheus metrics server
    try:
        from prometheus_client import start_http_server
        start_http_server(8000)
        logger.info("Prometheus metrics server started on port 8000")
    except Exception as e:
        logger.warning(f"Could not start Prometheus server: {e}")

    # Initialize orchestrator
    from src.orchestrator import KalshiBotOrchestrator

    orchestrator = KalshiBotOrchestrator(
        stations=stations,
        dry_run=dry_run,
    )

    # Set up graceful shutdown
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def handle_shutdown(sig: int, frame: object) -> None:
        logger.info(f"Received signal {sig}, shutting down gracefully...")
        orchestrator.request_shutdown()

    signal.signal(signal.SIGTERM, handle_shutdown)
    signal.signal(signal.SIGINT, handle_shutdown)

    # Run the orchestrator
    try:
        loop.run_until_complete(orchestrator.run())
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down")
        orchestrator.request_shutdown()
    finally:
        loop.close()
        logger.info("KalshiBot 3.0 stopped.")


if __name__ == "__main__":
    main()
