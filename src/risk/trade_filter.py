"""Trade Filter — multi-layer filter that eliminates low-quality trades.

Adapted from KalshiBot 2.0's 5-layer filter for 3.0's architecture.
3.0 doesn't have pattern types, so we simplify to generic price/edge/position
limits that protect capital regardless of signal source.

Filter layers:
  1. Fee-adjusted edge gate (net edge > 3% after 7% Kalshi taker fee)
  2. Max concurrent positions (5)
  3. Per-city bracket limit (2 per city per settlement date)
  4. Max cost per contract (85c — don't overpay)
  5. Min contracts per order (5 — or skip if minimum cost > 5% of account)
"""

from __future__ import annotations

from dataclasses import dataclass

from loguru import logger

# --- Constants ---

KALSHI_TAKER_FEE = 0.07
MIN_NET_EDGE = 0.03  # 3% net edge after fees

MAX_CONCURRENT_POSITIONS = 5
MAX_BRACKETS_PER_CITY_DATE = 2
MAX_COST_PER_CONTRACT = 85  # cents
MIN_CONTRACTS = 5


@dataclass
class FilterResult:
    """Result from the trade filter."""
    passed: bool
    rejected_by: str = ""
    rejection_reason: str = ""


class TradeFilter:
    """Multi-layer trade filter for 3.0."""

    def __init__(self) -> None:
        self._active_tickers: set[str] = set()
        self._active_cities: set[str] = set()

    def update_active_positions(
        self,
        active_tickers: set[str],
        active_cities: set[str],
    ) -> None:
        """Update the set of active positions for concurrent position tracking."""
        self._active_tickers = active_tickers
        self._active_cities = active_cities

    def filter(
        self,
        ticker: str,
        city: str,
        side: str,
        raw_edge: float,
        market_price_yes: float,
        bankroll_cents: int,
        city_date_brackets: dict[str, int] | None = None,
        n_active_positions: int | None = None,
    ) -> FilterResult:
        """Apply multi-layer filter to a trade candidate.

        Args:
            ticker: Kalshi market ticker.
            city: City code (e.g., "NY", "CHI").
            side: "YES" or "NO".
            raw_edge: Absolute raw edge (always positive).
            market_price_yes: Market YES price (0-1 scale).
            bankroll_cents: Current bankroll in cents.
            city_date_brackets: Dict of "CITY:DATE" -> bracket count.
            n_active_positions: Number of currently active positions.

        Returns:
            FilterResult indicating pass/fail and reason.
        """
        # Layer 1: Fee-adjusted edge gate
        # Fee is 7% of winnings. For YES buy: fee = 0.07*(1-c). For NO: fee = 0.07*c.
        if side == "YES":
            fee_drag = KALSHI_TAKER_FEE * (1.0 - market_price_yes)
        elif side == "NO":
            fee_drag = KALSHI_TAKER_FEE * market_price_yes
        else:
            fee_drag = KALSHI_TAKER_FEE * max(market_price_yes, 1.0 - market_price_yes)
        net_edge = raw_edge - fee_drag
        if net_edge <= MIN_NET_EDGE:
            return FilterResult(
                passed=False,
                rejected_by="fee_adjusted_edge",
                rejection_reason=(
                    f"Net edge {net_edge:.1%} <= {MIN_NET_EDGE:.0%} "
                    f"(raw={raw_edge:.1%}, fee_drag={fee_drag:.1%})"
                ),
            )

        # Layer 2: Max concurrent positions
        active_count = n_active_positions if n_active_positions is not None else len(self._active_tickers)
        if active_count >= MAX_CONCURRENT_POSITIONS and ticker not in self._active_tickers:
            return FilterResult(
                passed=False,
                rejected_by="max_concurrent_positions",
                rejection_reason=(
                    f"Already at {active_count}/{MAX_CONCURRENT_POSITIONS} positions"
                ),
            )

        # Layer 3: Per-city bracket limit
        if city_date_brackets and city:
            settle_date = ticker.split("-")[1] if "-" in ticker else "UNK"
            bracket_key = f"{city}:{settle_date}"
            bracket_count = city_date_brackets.get(bracket_key, 0)
            if bracket_count >= MAX_BRACKETS_PER_CITY_DATE:
                return FilterResult(
                    passed=False,
                    rejected_by="bracket_limit",
                    rejection_reason=(
                        f"{city} already has {bracket_count}/{MAX_BRACKETS_PER_CITY_DATE} "
                        f"brackets for {settle_date}"
                    ),
                )

        # Layer 4: Max cost per contract
        if side == "YES":
            cost_per_contract = int(market_price_yes * 100)
        else:
            cost_per_contract = int((1.0 - market_price_yes) * 100)

        if cost_per_contract > MAX_COST_PER_CONTRACT:
            return FilterResult(
                passed=False,
                rejected_by="max_cost_per_contract",
                rejection_reason=(
                    f"Cost {cost_per_contract}c > max {MAX_COST_PER_CONTRACT}c "
                    f"(bad risk/reward)"
                ),
            )

        # Layer 5: Min contracts check (pre-flight — actual enforcement in sizer)
        if bankroll_cents > 0 and cost_per_contract > 0:
            min_cost = MIN_CONTRACTS * cost_per_contract
            # Only enforce min contracts if it would be affordable (< 5% of account)
            if min_cost > bankroll_cents * 0.05:
                return FilterResult(
                    passed=False,
                    rejected_by="min_contracts_unaffordable",
                    rejection_reason=(
                        f"Min {MIN_CONTRACTS} contracts @ {cost_per_contract}c = "
                        f"${min_cost/100:.2f} > 5% of ${bankroll_cents/100:.2f}"
                    ),
                )

        return FilterResult(passed=True)
