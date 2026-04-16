"""
Kelly Criterion Bet Sizer — Sprint 6/9 (fee-aware).

Implements fractional Kelly criterion for binary prediction markets with
full risk controls and Kalshi fee awareness.

THEORY FOR STUDENTS:
    Kelly criterion maximizes E[log(wealth)] — the geometric growth rate.
    This is more appropriate than maximizing E[wealth] because:
    1. A strategy that goes to zero once ruins you forever (ruin is absorbing)
    2. Log utility naturally captures the diminishing marginal value of wealth
    3. Over many trades, the geometric mean matters more than arithmetic mean

    The single-bet Kelly formula for a binary market where YES costs c cents
    and pays 100c if it wins:

        f* = (p * (1/c - 1) - (1-p)) / (1/c - 1)

    Simplified:
        f* = (p - c) / (1 - c)

    This is just: (edge) / (net odds)

    We use 30%-KELLY (f = f* * 0.30) because:
    1. Our probability estimates have ~5% standard error from EMOS
    2. We run multiple positions simultaneously (portfolio Kelly applies)
    3. Fractional Kelly has much better drawdown characteristics
    4. Account for Kalshi's 7% taker fee on winnings

FEE-AWARE KELLY:
    Kalshi charges 7% on winnings for taker orders. The fee-aware Kelly
    formula adjusts the payout:
        net_win = gross_win * (1 - fee_rate)
        f* = (p * net_win - (1-p) * cost) / net_win

MULTI-ASSET KELLY:
    When betting multiple markets simultaneously, the single-bet Kelly formula
    overestimates optimal size because correlated bets move together. For
    weather markets, high correlation occurs when:
    - Same station, adjacent days (temperature autocorrelation ~0.7)
    - Geographically proximate stations during same weather system
    - All markets affected by the same model run

    We use the Thorp approximation: scale each bet by 1/sqrt(N_correlated)
    where N_correlated is the effective number of independent bets.

    Correlation estimates:
    - Same station: rho = 0.6
    - Adjacent stations, same region: rho = 0.3
    - Different regions: rho = 0.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from loguru import logger


# --- Data Classes ---


@dataclass
class KellyResult:
    """Result of the Kelly criterion computation for a single market.

    Attributes:
        f_yes: Kelly fraction for a YES bet. Negative means no edge on YES.
        f_no: Kelly fraction for a NO bet. Negative means no edge on NO.
        best_side: "YES", "NO", or "PASS" (no edge either direction).
        best_f: The winning Kelly fraction (0 if PASS).
        edge_cents: Expected profit per 100c contract in the best direction.
        breakeven_price: Market price at which edge would be exactly 0.
    """
    f_yes: float = 0.0
    f_no: float = 0.0
    best_side: str = "PASS"
    best_f: float = 0.0
    edge_cents: float = 0.0
    breakeven_price: float = 0.0


@dataclass
class BetOpportunity:
    """A potential bet identified by the alpha system.

    Attributes:
        ticker: Kalshi market ticker.
        station: ICAO station code.
        target_date: Settlement date.
        side: "YES" or "NO".
        settlement_probability: Our calibrated P(YES).
        market_price: Current market price for YES (0-1 scale).
        edge_cents: Expected edge in cents.
        signal_breakdown: Which alpha signals contribute to this edge.
        region: Station's geographic region for correlation grouping.
    """
    ticker: str
    station: str
    target_date: str = ""
    side: str = "YES"
    settlement_probability: float = 0.5
    market_price: float = 0.5
    edge_cents: float = 0.0
    signal_breakdown: dict[str, float] = field(default_factory=dict)
    region: str = ""


@dataclass
class SizedOrder:
    """An order sized by the Kelly criterion with risk controls applied.

    Attributes:
        ticker: Kalshi market ticker.
        side: "YES" or "NO".
        price_cents: Limit price in cents.
        contracts: Number of contracts to buy.
        expected_edge_cents: Expected profit per contract in cents.
        kelly_fraction: The Kelly fraction used for sizing.
        risk_controls_applied: List of risk control rules that were applied.
    """
    ticker: str
    side: str = "YES"
    price_cents: int = 0
    contracts: int = 0
    expected_edge_cents: float = 0.0
    kelly_fraction: float = 0.0
    risk_controls_applied: list[str] = field(default_factory=list)


# --- Station Region Mapping ---

STATION_REGIONS = {
    "KNYC": "northeast", "KBOS": "northeast", "KDCA": "northeast",
    "KMDW": "midwest", "KMSP": "midwest",
    "KHOU": "south", "KDFW": "south", "KATL": "south", "KMIA": "south",
    "KPHX": "west", "KDEN": "west", "KLAX": "west",
    "KSFO": "west", "KSEA": "west", "KLAS": "west",
}


# --- Kelly Sizer ---


class KellySizer:
    """Implements fractional Kelly criterion for binary prediction markets.

    THEORY FOR STUDENTS:
        Kelly criterion maximizes E[log(wealth)] — the geometric growth rate.
        This is more appropriate than maximizing E[wealth] because:
        1. A strategy that goes to zero once ruins you forever (ruin is absorbing)
        2. Log utility naturally captures the diminishing marginal value of wealth
        3. Over many trades, the geometric mean matters more than arithmetic mean

        The single-bet Kelly formula for a binary market:
            f* = (p * (1/c - 1) - (1-p)) / (1/c - 1)
        where c is the cost in [0, 1] (e.g., 0.42 for a 42-cent contract)

        Simplified: f* = (p - c) / (1 - c)
        This is just: (edge) / (net odds)

        We use 30%-KELLY (f = f* * 0.30) because:
        1. Our probability estimates have ~5% standard error from EMOS
        2. We run multiple positions simultaneously (portfolio Kelly applies)
        3. Fractional Kelly has much better drawdown characteristics
        4. Must account for Kalshi's 7% taker fee

    Usage:
        sizer = KellySizer()
        result = sizer.compute_single_bet_kelly(p_yes=0.55, market_price_yes=0.42)
        # result.best_side = "YES", result.best_f ≈ 0.067 (30% Kelly)
    """

    # Hard risk limits (never violated)
    MAX_SINGLE_BET_PCT = 0.03       # 3% of bankroll max per trade (proportionate to 70% cap)
    MAX_PORTFOLIO_EXPOSURE_PCT = 0.70  # 70% total open risk
    MIN_EDGE_CENTS = 3.0            # 3c minimum expected edge
    MAX_SPREAD_CENTS = 8.0          # Don't bet in illiquid markets
    MIN_CONTRACTS = 1               # Orders must be at least 1 contract
    MAX_CONTRACTS = 15              # Price impact limit (conservative for <$1k accounts)

    # Fee constants
    KALSHI_TAKER_FEE = 0.07
    KALSHI_MAKER_FEE = 0.0175

    def compute_single_bet_kelly(
        self,
        p_yes: float,
        market_price_yes: float,
        kelly_fraction: float = 0.30,
    ) -> KellyResult:
        """Compute fee-aware Kelly-optimal fraction for a binary contract.

        Accounts for Kalshi's 7% taker fee on winnings. For a YES buy at
        cost c, net_win = (1-c) * (1 - fee). For NO buy at cost (1-c),
        net_win = c * (1 - fee).

        Kelly formula with fees:
            f* = (p * net_win - (1-p) * cost) / net_win

        Args:
            p_yes: Calibrated probability of YES outcome (0 to 1).
            market_price_yes: Current market price for YES (0 to 1).
            kelly_fraction: Fraction of full Kelly to use (default 0.30).

        Returns:
            KellyResult with both YES and NO fractions and the best side.
        """
        # Clamp inputs
        p_yes = max(0.0, min(1.0, p_yes))
        c = market_price_yes
        fee_rate = self.KALSHI_TAKER_FEE

        # Handle degenerate prices
        if c <= 0.0 or c >= 1.0:
            return KellyResult(breakeven_price=p_yes)

        # YES side: cost=c, gross_win=(1-c), net_win=(1-c)*(1-fee)
        net_win_yes = (1.0 - c) * (1.0 - fee_rate)
        if net_win_yes > 0:
            f_yes_full = (p_yes * net_win_yes - (1.0 - p_yes) * c) / net_win_yes
        else:
            f_yes_full = -1.0

        # NO side: cost=(1-c), gross_win=c, net_win=c*(1-fee)
        p_no = 1.0 - p_yes
        net_win_no = c * (1.0 - fee_rate)
        if net_win_no > 0:
            f_no_full = (p_no * net_win_no - (1.0 - p_no) * (1.0 - c)) / net_win_no
        else:
            f_no_full = -1.0

        # Apply fractional Kelly
        f_yes = max(0.0, f_yes_full) * kelly_fraction
        f_no = max(0.0, f_no_full) * kelly_fraction

        # Determine best side (based on full Kelly fractions)
        if f_yes_full > 0 and f_yes_full >= f_no_full:
            best_side = "YES"
            best_f = f_yes
            # Edge in cents accounts for fee
            edge_cents = (p_yes * net_win_yes - (1.0 - p_yes) * c) * 100.0
        elif f_no_full > 0 and f_no_full > f_yes_full:
            best_side = "NO"
            best_f = f_no
            edge_cents = (p_no * net_win_no - p_yes * (1.0 - c)) * 100.0
        else:
            best_side = "PASS"
            best_f = 0.0
            edge_cents = 0.0

        return KellyResult(
            f_yes=f_yes,
            f_no=f_no,
            best_side=best_side,
            best_f=best_f,
            edge_cents=edge_cents,
            breakeven_price=p_yes,
        )

    def compute_fee_aware_kelly(
        self,
        p_yes: float,
        market_price_cents: int,
        is_buy_yes: bool,
        kelly_multiplier: float = 0.30,
        is_maker: bool = False,
    ) -> float:
        """Compute fee-aware Kelly fraction for a binary contract.

        Kalshi charges 7% on taker winnings, 1.75% on maker winnings.
        The fee reduces the effective payout, which must be accounted for
        in the Kelly formula.

        Kelly formula with fees:
            net_win = gross_win * (1 - fee_rate)
            net_loss = cost
            f* = (p * net_win - (1-p) * net_loss) / net_win

        Args:
            p_yes: Calibrated probability of YES outcome (0 to 1).
            market_price_cents: Market YES price in cents (1-99).
            is_buy_yes: True for YES buys, False for NO buys.
            kelly_multiplier: Fraction of full Kelly (default 0.30).
            is_maker: If True, use maker fee (1.75%) instead of taker (7%).

        Returns:
            Fraction of bankroll to deploy (0 to 0.20 cap).
        """
        fee_rate = self.KALSHI_MAKER_FEE if is_maker else self.KALSHI_TAKER_FEE

        if is_buy_yes:
            cost = market_price_cents / 100.0
            gross_win = (100 - market_price_cents) / 100.0
        else:
            cost = (100 - market_price_cents) / 100.0
            gross_win = market_price_cents / 100.0

        net_win = gross_win * (1.0 - fee_rate)
        net_loss = cost

        if net_win <= 0:
            return 0.0

        # For NO buys: we win when NO wins = 1 - p_yes
        p = p_yes if is_buy_yes else (1.0 - p_yes)
        kelly = (p * net_win - (1.0 - p) * net_loss) / net_win

        if kelly <= 0:
            return 0.0

        # Apply multiplier, cap at 20%
        return min(kelly * kelly_multiplier, 0.20)

    def compute_portfolio_kelly(
        self,
        opportunities: list[BetOpportunity],
        current_positions: list,
        bankroll: float,
    ) -> list[SizedOrder]:
        """Multi-asset Kelly sizing with correlation adjustment (Thorp method).

        THEORY:
            When betting multiple markets simultaneously, the single-bet Kelly
            formula overestimates optimal size because correlated bets move
            together. For weather markets, high correlation occurs when:
            - Same station, adjacent days (temperature autocorrelation ~0.7)
            - Geographically proximate stations during same weather system
            - All markets affected by the same model run

            Correlation-adjusted Kelly approximation (Thorp method):
            Scale each bet by 1/sqrt(N_correlated) where N_correlated is the
            effective number of independent bets.

            Correlation estimates:
            - Same station: rho = 0.6
            - Adjacent stations, same region: rho = 0.3
            - Different regions: rho = 0.0

        Args:
            opportunities: List of BetOpportunity objects.
            current_positions: List of existing positions for exposure calc.
            bankroll: Current bankroll in dollars.

        Returns:
            List of SizedOrder objects, one per tradeable opportunity.
        """
        if bankroll <= 0 or not opportunities:
            return []

        sized_orders: list[SizedOrder] = []

        # Compute effective N_correlated for each opportunity
        for opp in opportunities:
            kelly_result = self.compute_single_bet_kelly(
                p_yes=opp.settlement_probability,
                market_price_yes=opp.market_price,
            )

            if kelly_result.best_side == "PASS":
                continue

            # Correlation adjustment: count correlated positions
            n_correlated = 1.0
            for other in opportunities:
                if other.ticker == opp.ticker:
                    continue
                rho = self._estimate_correlation(opp, other)
                if rho > 0:
                    n_correlated += rho

            # Also count existing positions
            for pos in current_positions:
                pos_station = getattr(pos, "station", "")
                pos_region = STATION_REGIONS.get(pos_station, "")
                opp_region = opp.region or STATION_REGIONS.get(opp.station, "")
                if pos_station == opp.station:
                    n_correlated += 0.6
                elif pos_region == opp_region and pos_region:
                    n_correlated += 0.3

            # Scale Kelly by 1/sqrt(N_correlated)
            correlation_scale = 1.0 / (n_correlated ** 0.5)
            adjusted_f = kelly_result.best_f * correlation_scale

            # Convert fraction to dollar amount and then to contracts
            dollar_amount = adjusted_f * bankroll
            side = kelly_result.best_side
            if side == "YES":
                price_cents = int(opp.market_price * 100)
            else:
                price_cents = int((1.0 - opp.market_price) * 100)

            price_cents = max(1, min(99, price_cents))
            contracts = int(dollar_amount * 100 / price_cents) if price_cents > 0 else 0

            if contracts < self.MIN_CONTRACTS:
                continue

            order = SizedOrder(
                ticker=opp.ticker,
                side=side,
                price_cents=price_cents,
                contracts=contracts,
                expected_edge_cents=kelly_result.edge_cents,
                kelly_fraction=adjusted_f,
                risk_controls_applied=[],
            )

            # Apply risk controls
            current_exposure = sum(
                getattr(p, "contracts", 0) * getattr(p, "avg_price_cents", 0) / 100.0
                for p in current_positions
            )
            order = self.apply_risk_controls(
                order, bankroll, current_exposure,
                spread_cents=getattr(opp, "spread_cents", 0.0),
            )

            if order.contracts >= self.MIN_CONTRACTS:
                sized_orders.append(order)

        return sized_orders

    def apply_risk_controls(
        self,
        raw_order: SizedOrder,
        bankroll: float,
        current_exposure: float,
        spread_cents: float = 0.0,
    ) -> SizedOrder:
        """Apply hard risk limits before any order is placed.

        Hard limits (never violated):
            1. MAX_SINGLE_BET_PCT (3%): No single bet > 3% of bankroll
            2. MAX_PORTFOLIO_EXPOSURE_PCT (70%): Total open risk < 70% bankroll
            3. MIN_EDGE_CENTS (3c): Never bet with < 3c expected edge
            4. MAX_SPREAD_CENTS (8c): Never bet in illiquid markets (spread > 8c)
            5. MIN_CONTRACTS (1): Orders must be at least 1 contract
            6. MAX_CONTRACTS (15): No single order > 15 contracts (price impact)

        Soft limits (logged but not hard-blocked):
            - Position age > 4 hours: flag for human review
            - Same station 3+ concurrent positions: warn about concentration

        Args:
            raw_order: The order before risk controls.
            bankroll: Current bankroll in dollars.
            current_exposure: Current total exposure in dollars.
            spread_cents: Current bid-ask spread in cents.

        Returns:
            Modified SizedOrder with risk controls applied.
        """
        order = SizedOrder(
            ticker=raw_order.ticker,
            side=raw_order.side,
            price_cents=raw_order.price_cents,
            contracts=raw_order.contracts,
            expected_edge_cents=raw_order.expected_edge_cents,
            kelly_fraction=raw_order.kelly_fraction,
            risk_controls_applied=list(raw_order.risk_controls_applied),
        )

        # 1. Min edge check
        if abs(order.expected_edge_cents) < self.MIN_EDGE_CENTS:
            order.contracts = 0
            order.risk_controls_applied.append(
                f"BLOCKED: edge {order.expected_edge_cents:.1f}c < "
                f"min {self.MIN_EDGE_CENTS}c"
            )
            return order

        # 2. Max spread check
        if spread_cents > self.MAX_SPREAD_CENTS:
            order.contracts = 0
            order.risk_controls_applied.append(
                f"BLOCKED: spread {spread_cents:.0f}c > max {self.MAX_SPREAD_CENTS}c"
            )
            return order

        # 3. Max single bet size (2% of bankroll)
        if bankroll > 0:
            max_dollar = bankroll * self.MAX_SINGLE_BET_PCT
            order_dollar = order.contracts * order.price_cents / 100.0
            if order_dollar > max_dollar:
                old_contracts = order.contracts
                order.contracts = max(
                    1,
                    int(max_dollar * 100 / order.price_cents)
                    if order.price_cents > 0 else 0,
                )
                order.risk_controls_applied.append(
                    f"CAPPED: {old_contracts} -> {order.contracts} contracts "
                    f"(3% max = ${max_dollar:.2f})"
                )

        # 4. Portfolio exposure limit (70%)
        if bankroll > 0:
            max_total = bankroll * self.MAX_PORTFOLIO_EXPOSURE_PCT
            order_dollar = order.contracts * order.price_cents / 100.0
            if current_exposure + order_dollar > max_total:
                remaining = max(0, max_total - current_exposure)
                old_contracts = order.contracts
                order.contracts = max(
                    0,
                    int(remaining * 100 / order.price_cents)
                    if order.price_cents > 0 else 0,
                )
                order.risk_controls_applied.append(
                    f"CAPPED: portfolio exposure limit ({old_contracts} -> "
                    f"{order.contracts}, remaining=${remaining:.2f})"
                )

        # 5. Max contracts per order
        if order.contracts > self.MAX_CONTRACTS:
            order.contracts = self.MAX_CONTRACTS
            order.risk_controls_applied.append(
                f"CAPPED: max {self.MAX_CONTRACTS} contracts per order"
            )

        # 6. Min contracts
        if order.contracts < self.MIN_CONTRACTS:
            order.contracts = 0
            order.risk_controls_applied.append(
                "BLOCKED: order size below minimum 1 contract"
            )

        return order

    @staticmethod
    def _estimate_correlation(opp1: BetOpportunity, opp2: BetOpportunity) -> float:
        """Estimate pairwise correlation between two bet opportunities.

        Uses a simple rule-based estimator:
        - Same station: rho = 0.6
        - Adjacent stations, same region: rho = 0.3
        - Different regions: rho = 0.0

        Args:
            opp1: First opportunity.
            opp2: Second opportunity.

        Returns:
            Estimated correlation coefficient.
        """
        if opp1.station == opp2.station:
            return 0.6

        region1 = opp1.region or STATION_REGIONS.get(opp1.station, "")
        region2 = opp2.region or STATION_REGIONS.get(opp2.station, "")

        if region1 and region1 == region2:
            return 0.3

        return 0.0
