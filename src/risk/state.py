"""Persisted risk state — survives bot restarts.

Tracks:
  - Peak balance (for drawdown calculation)
  - Daily and weekly P&L
  - Consecutive loss counter
  - Last pause timestamp
  - Per-city deployment tracking
  - Trade history (last 50 trades for win rate)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

_STATE_FILE = Path("data/risk_state.json")
_MAX_TRADE_HISTORY = 50


@dataclass
class TradeRecord:
    """A single trade outcome for historical tracking."""
    ticker: str
    station: str
    city: str
    side: str
    contracts: int
    price_cents: int
    pnl_cents: int
    timestamp: str
    is_win: bool


@dataclass
class RiskStateData:
    """Serializable risk state."""

    # Balance tracking
    peak_balance_cents: int = 0
    current_balance_cents: int = 0

    # Daily P&L
    daily_pnl_cents: int = 0
    daily_date: str = ""  # YYYY-MM-DD

    # Weekly P&L
    weekly_pnl_cents: int = 0
    weekly_start_date: str = ""  # YYYY-MM-DD (Monday)

    # Consecutive losses
    consecutive_losses: int = 0

    # Pause state
    paused_until: str = ""  # ISO timestamp or empty

    # Per-city deployment (cents committed today)
    city_deployed_cents: dict[str, int] = field(default_factory=dict)

    # Per-city-date bracket counts
    city_date_brackets: dict[str, int] = field(default_factory=dict)

    # Daily deployment total
    daily_deployed_cents: int = 0

    # Trade history (last N trades for win rate calc)
    trade_history: list[dict] = field(default_factory=list)

    # Trades today count
    trades_today: int = 0
    wins_today: int = 0
    losses_today: int = 0

    # Persistence metadata
    last_saved: str = ""


class RiskState:
    """Manages risk state with disk persistence."""

    def __init__(self, state_file: Path | None = _STATE_FILE):
        self._state_file = state_file
        self.data = RiskStateData()
        self._load()

    def _load(self) -> None:
        """Load state from disk if it exists."""
        if not self._state_file or not self._state_file.exists():
            return
        try:
            raw = json.loads(self._state_file.read_text())
            self.data = RiskStateData(
                peak_balance_cents=int(raw.get("peak_balance_cents", 0)),
                current_balance_cents=int(raw.get("current_balance_cents", 0)),
                daily_pnl_cents=int(raw.get("daily_pnl_cents", 0)),
                daily_date=raw.get("daily_date", ""),
                weekly_pnl_cents=int(raw.get("weekly_pnl_cents", 0)),
                weekly_start_date=raw.get("weekly_start_date", ""),
                consecutive_losses=int(raw.get("consecutive_losses", 0)),
                paused_until=raw.get("paused_until", ""),
                city_deployed_cents={
                    k: int(v) for k, v in raw.get("city_deployed_cents", {}).items()
                },
                city_date_brackets={
                    k: int(v) for k, v in raw.get("city_date_brackets", {}).items()
                },
                daily_deployed_cents=int(raw.get("daily_deployed_cents", 0)),
                trade_history=raw.get("trade_history", []),
                trades_today=int(raw.get("trades_today", 0)),
                wins_today=int(raw.get("wins_today", 0)),
                losses_today=int(raw.get("losses_today", 0)),
                last_saved=raw.get("last_saved", ""),
            )
            logger.info(
                f"RISK_STATE: Loaded from disk — peak=${self.data.peak_balance_cents/100:.2f} "
                f"daily_pnl={self.data.daily_pnl_cents}c consec_losses={self.data.consecutive_losses}"
            )
        except Exception as e:
            logger.warning(f"RISK_STATE: Failed to load from disk: {e}")

    def save(self) -> None:
        """Persist state to disk."""
        if not self._state_file:
            return
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            self.data.last_saved = datetime.now(timezone.utc).isoformat()
            self._state_file.write_text(json.dumps(asdict(self.data), indent=2))
        except Exception as e:
            logger.warning(f"RISK_STATE: Failed to save: {e}")

    def reset_daily(self, date_str: str, balance_cents: int) -> None:
        """Reset daily counters. Called at start of each trading day."""
        if self.data.daily_date == date_str:
            return
        self.data.daily_pnl_cents = 0
        self.data.daily_date = date_str
        self.data.daily_deployed_cents = 0
        self.data.city_deployed_cents.clear()
        self.data.city_date_brackets.clear()
        self.data.trades_today = 0
        self.data.wins_today = 0
        self.data.losses_today = 0
        self.data.current_balance_cents = balance_cents
        if balance_cents > self.data.peak_balance_cents:
            self.data.peak_balance_cents = balance_cents
        self.save()
        logger.info(
            f"RISK_STATE: Daily reset for {date_str}, "
            f"balance=${balance_cents/100:.2f}, peak=${self.data.peak_balance_cents/100:.2f}"
        )

    def reset_weekly(self, week_start: str) -> None:
        """Reset weekly P&L counter. Called on Monday."""
        if self.data.weekly_start_date == week_start:
            return
        self.data.weekly_pnl_cents = 0
        self.data.weekly_start_date = week_start
        self.save()
        logger.info(f"RISK_STATE: Weekly reset for week starting {week_start}")

    def update_balance(self, balance_cents: int) -> None:
        """Update current balance and peak."""
        self.data.current_balance_cents = balance_cents
        if balance_cents > self.data.peak_balance_cents:
            self.data.peak_balance_cents = balance_cents

    def record_trade(self, record: TradeRecord) -> None:
        """Record a completed trade outcome."""
        self.data.daily_pnl_cents += record.pnl_cents
        self.data.weekly_pnl_cents += record.pnl_cents
        self.data.trades_today += 1

        if record.is_win:
            self.data.wins_today += 1
            self.data.consecutive_losses = 0
        else:
            self.data.losses_today += 1
            self.data.consecutive_losses += 1

        # Append to history, trim to max
        self.data.trade_history.append({
            "ticker": record.ticker,
            "station": record.station,
            "city": record.city,
            "side": record.side,
            "pnl_cents": record.pnl_cents,
            "is_win": record.is_win,
            "timestamp": record.timestamp,
        })
        if len(self.data.trade_history) > _MAX_TRADE_HISTORY:
            self.data.trade_history = self.data.trade_history[-_MAX_TRADE_HISTORY:]

        self.save()

    def commit_deployment(self, position_cents: int, city: str, ticker: str) -> None:
        """Record that an order was placed (for deployment cap tracking)."""
        self.data.daily_deployed_cents += position_cents
        if city:
            self.data.city_deployed_cents[city] = (
                self.data.city_deployed_cents.get(city, 0) + position_cents
            )
        if city and ticker:
            settle_date = ticker.split("-")[1] if "-" in ticker else "UNK"
            bracket_key = f"{city}:{settle_date}"
            self.data.city_date_brackets[bracket_key] = (
                self.data.city_date_brackets.get(bracket_key, 0) + 1
            )
        self.save()

    def sync_with_positions(self, active_tickers: set[str], ticker_to_city: dict[str, str]) -> None:
        """Sync bracket counts and city deployment with actual open positions.

        Called on startup to correct stale state from closed positions.
        Rebuilds city_date_brackets from the set of currently active tickers.
        """
        old_brackets = dict(self.data.city_date_brackets)
        self.data.city_date_brackets.clear()
        self.data.city_deployed_cents = {}
        self.data.daily_deployed_cents = 0

        for ticker in active_tickers:
            city = ticker_to_city.get(ticker, "")
            if city and "-" in ticker:
                settle_date = ticker.split("-")[1]
                bracket_key = f"{city}:{settle_date}"
                self.data.city_date_brackets[bracket_key] = (
                    self.data.city_date_brackets.get(bracket_key, 0) + 1
                )

        if old_brackets != self.data.city_date_brackets:
            logger.info(
                f"RISK_STATE: Synced brackets with live positions. "
                f"Old: {old_brackets} -> New: {dict(self.data.city_date_brackets)}"
            )
        self.save()

    def get_city_win_rate(self, city: str) -> float:
        """Compute historical win rate for a city from trade history."""
        city_trades = [
            t for t in self.data.trade_history if t.get("city") == city
        ]
        if len(city_trades) < 3:
            return 0.5  # Not enough data, return neutral
        wins = sum(1 for t in city_trades if t.get("is_win", False))
        return wins / len(city_trades)

    @property
    def drawdown_pct(self) -> float:
        """Current drawdown from peak balance as a fraction (0.0 to 1.0)."""
        if self.data.peak_balance_cents <= 0:
            return 0.0
        return max(
            0.0,
            1.0 - (self.data.current_balance_cents / self.data.peak_balance_cents),
        )
