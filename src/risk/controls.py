"""Risk Controls — enforces strict risk limits to prevent catastrophic losses.

Ported from KalshiBot 2.0's V4 risk controls, adapted for 3.0.

Controls:
  - Daily loss limit: 5% of account balance
  - Weekly loss limit: 12% of account balance
  - Consecutive loss tracking: 3 losses -> 24h pause
  - Drawdown protection:
      20% from peak -> high-conviction only (score >= 85)
      35% from peak -> half all sizes
      50% from peak -> halt all trading
  - Daily deployment cap: 70% of account max deployed per day
  - Per-city deployment cap: 35% of account per city
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from loguru import logger

from src.risk.state import RiskState

# --- Constants ---

DAILY_LOSS_LIMIT_PCT = 0.05
WEEKLY_LOSS_LIMIT_PCT = 0.12
CONSECUTIVE_LOSS_PAUSE = 3
CONSECUTIVE_LOSS_PAUSE_HOURS = 24
DRAWDOWN_CAUTION_PCT = 0.20  # High-conviction only
DRAWDOWN_REDUCE_PCT = 0.35   # Half all sizes
DRAWDOWN_HALT_PCT = 0.50     # Stop all trading
DAILY_DEPLOY_CAP_PCT = 0.70
MAX_PER_CITY_PCT = 0.35


class RiskControls:
    """Enforces risk limits using persisted RiskState."""

    def __init__(self, risk_state: RiskState):
        self._state = risk_state

    @property
    def state(self) -> RiskState:
        return self._state

    def can_trade(self, conviction_score: float = 0.0) -> tuple[bool, str]:
        """Check if trading is allowed given current risk state.

        Args:
            conviction_score: The conviction score of the proposed trade (0-100).

        Returns:
            (allowed, reason) tuple.
        """
        data = self._state.data

        # Check consecutive loss pause
        if data.paused_until:
            try:
                pause_end = datetime.fromisoformat(data.paused_until)
                if datetime.now(timezone.utc) < pause_end:
                    return False, (
                        f"Paused until {data.paused_until} "
                        f"({data.consecutive_losses} consecutive losses)"
                    )
                else:
                    # Pause expired, clear it
                    data.paused_until = ""
                    data.consecutive_losses = 0
                    self._state.save()
                    logger.info("RISK: Pause period ended, resuming trading")
            except (ValueError, TypeError):
                data.paused_until = ""

        # Check if we SHOULD pause (consecutive losses hit threshold)
        if data.consecutive_losses >= CONSECUTIVE_LOSS_PAUSE and not data.paused_until:
            pause_until = datetime.now(timezone.utc) + timedelta(
                hours=CONSECUTIVE_LOSS_PAUSE_HOURS
            )
            data.paused_until = pause_until.isoformat()
            self._state.save()
            logger.warning(
                f"RISK: {CONSECUTIVE_LOSS_PAUSE} consecutive losses — "
                f"pausing until {data.paused_until}"
            )
            return False, f"Paused: {data.consecutive_losses} consecutive losses"

        balance = data.current_balance_cents
        if balance <= 0:
            return False, "No balance"

        # Daily loss limit (5% of balance)
        daily_limit = max(500, int(balance * DAILY_LOSS_LIMIT_PCT))
        if data.daily_pnl_cents <= -daily_limit:
            return False, (
                f"Daily loss limit reached: {data.daily_pnl_cents}c / -{daily_limit}c "
                f"({DAILY_LOSS_LIMIT_PCT:.0%} of ${balance/100:.2f})"
            )

        # Weekly loss limit (12% of balance)
        weekly_limit = max(1000, int(balance * WEEKLY_LOSS_LIMIT_PCT))
        if data.weekly_pnl_cents <= -weekly_limit:
            return False, (
                f"Weekly loss limit reached: {data.weekly_pnl_cents}c / -{weekly_limit}c "
                f"({WEEKLY_LOSS_LIMIT_PCT:.0%} of ${balance/100:.2f})"
            )

        # Drawdown protection
        dd = self._state.drawdown_pct
        if dd >= DRAWDOWN_HALT_PCT:
            return False, (
                f"HALT: Drawdown {dd:.0%} >= {DRAWDOWN_HALT_PCT:.0%} — "
                f"all trading stopped"
            )
        if dd >= DRAWDOWN_REDUCE_PCT:
            # Trading allowed but at reduced size (enforced by get_size_multiplier)
            logger.warning(
                f"RISK: Drawdown {dd:.0%} >= {DRAWDOWN_REDUCE_PCT:.0%} — "
                f"sizes halved"
            )
        if dd >= DRAWDOWN_CAUTION_PCT:
            # Only high-conviction trades allowed
            if conviction_score < 85:
                return False, (
                    f"Drawdown {dd:.0%} >= {DRAWDOWN_CAUTION_PCT:.0%} — "
                    f"conviction {conviction_score:.0f} < 85 required"
                )

        return True, "OK"

    def check_deployment_limits(
        self,
        position_cents: int,
        city: str,
    ) -> tuple[bool, str, int]:
        """Check if a proposed deployment fits within daily and city caps.

        Args:
            position_cents: Proposed position size in cents.
            city: City code.

        Returns:
            (allowed, reason, adjusted_position_cents) — position may be
            reduced to fit within caps.
        """
        data = self._state.data
        balance = data.current_balance_cents
        if balance <= 0:
            return False, "No balance", 0

        adjusted = position_cents

        # Daily deployment cap (70%)
        daily_cap = int(balance * DAILY_DEPLOY_CAP_PCT)
        daily_remaining = daily_cap - data.daily_deployed_cents
        if daily_remaining <= 0:
            return False, (
                f"Daily deployment cap exhausted: "
                f"${data.daily_deployed_cents/100:.2f} / ${daily_cap/100:.2f}"
            ), 0
        if adjusted > daily_remaining:
            adjusted = daily_remaining

        # Per-city cap (35%)
        city_cap = int(balance * MAX_PER_CITY_PCT)
        city_used = data.city_deployed_cents.get(city, 0)
        city_remaining = city_cap - city_used
        if city_remaining <= 0:
            return False, (
                f"City cap exhausted for {city}: "
                f"${city_used/100:.2f} / ${city_cap/100:.2f}"
            ), 0
        if adjusted > city_remaining:
            adjusted = city_remaining

        return True, "OK", adjusted

    def get_size_multiplier(self) -> float:
        """Get position size multiplier based on drawdown level.

        Returns:
            1.0 (normal), 0.5 (drawdown reduce), or 0.0 (halt).
        """
        dd = self._state.drawdown_pct
        if dd >= DRAWDOWN_HALT_PCT:
            return 0.0
        if dd >= DRAWDOWN_REDUCE_PCT:
            return 0.5
        return 1.0
