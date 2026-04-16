"""
KalshiBot 3.0 — Centralized Configuration via Pydantic BaseSettings.

All configuration is loaded from environment variables (with .env file support).
This ensures secrets never appear in code and every setting has a typed default.

Usage:
    from config.settings import settings
    print(settings.KALSHI_API_KEY)
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed, validated configuration for every KalshiBot subsystem."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
    )

    # --- Kalshi API ---
    KALSHI_API_KEY: str = ""
    KALSHI_API_SECRET: str = ""  # Legacy HMAC secret (if used)
    KALSHI_API_SECRET_RSA: str = ""  # RSA private key for HMAC-SHA256 signing
    KALSHI_BASE_URL: str = "https://api.elections.kalshi.com/trade-api/v2"
    KALSHI_WS_URL: str = "wss://api.elections.kalshi.com/trade-api/ws/v2"

    # --- Open-Meteo ---
    OPEN_METEO_API_KEY: str = ""

    # --- NOAA ---
    NOAA_S3_BUCKET: str = "noaa-hgefs-pds"

    # --- Risk Management ---
    MAX_PORTFOLIO_RISK_PCT: float = 0.02  # 2% max per trade
    KELLY_FRACTION: float = 0.25  # quarter-Kelly
    MIN_EDGE_PCT: float = 0.03  # 3 cent minimum edge after costs

    # --- EMOS Calibration ---
    EMOS_TRAINING_WINDOW_DAYS: int = 30

    # --- Logging ---
    LOG_LEVEL: str = "INFO"

    # --- WebSocket ---
    LOOP_INTERVAL_MS: int = 200  # Fast core loop tick interval in ms
    WS_RECONNECT_DELAY: float = 1.0  # Initial reconnect delay (seconds)
    WS_MAX_RECONNECT_DELAY: float = 60.0  # Max reconnect delay (seconds)
    WS_ZOMBIE_TIMEOUT: float = 120.0  # Force reconnect if no message (seconds)

    # --- Safety ---
    DRY_RUN: bool = True  # Paper trading by default, NEVER False until tested


# Singleton instance — import this everywhere
settings = Settings()
