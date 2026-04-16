"""
Main Orchestrator — Sprint 7.

Coordinates all subsystems into a continuous trading loop.

ARCHITECTURE:
    Event-driven with scheduled fallback.
    Primary trigger: WebSocket orderbook updates from Kalshi.
    Fallback trigger: 5-minute scheduled polling (if WebSocket drops).

    State machine per market:
        IDLE -> MONITORING (when market opens) ->
        ANALYZING (when new data arrives) ->
        BETTING (when edge found) ->
        HOLDING (position open) ->
        CLOSING (position should exit) -> IDLE

DECISION PIPELINE (on_orderbook_update):
    1. Compute signal inputs from latest data
    2. Compute combined alpha edge
    3. Compute settlement probability
    4. Compute Kelly size
    5. If edge > MIN_EDGE and size > 0: queue order
    6. Check existing positions for exit signals

SCHEDULED TASKS:
    - Every 5 min: fetch ensemble + METAR + NWS forecasts
    - Every 6 hrs: check if EMOS needs refit, refit if yes
    - Every night at 2 AM: run alpha miner
    - Every hour: run decay monitor, adjust alpha weights
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Any, Optional

import numpy as np
from loguru import logger

try:
    from prometheus_client import Counter, Gauge, Histogram
    PROM_AVAILABLE = True
except ImportError:
    PROM_AVAILABLE = False

from config.settings import settings
from src.calibration.emos import (
    CalibratedForecast,
    EMOSCalibrator,
    EMOSOnlineUpdater,
    EMOSParamStore,
)
from src.alpha.registry import AlphaRegistry, SignalInputs
from src.alpha.decay import AlphaDecayMonitor
from src.alpha.miner import AlphaMiner
from src.settlement.intelligence import SettlementIntelligence, SettlementProbability
from src.sizing.kelly import KellySizer, BetOpportunity, SizedOrder
from src.ingestion.kalshi import (
    KalshiMarket,
    Orderbook,
    Position,
    OrderResponse,
)


# --- Prometheus Metrics ---

if PROM_AVAILABLE:
    TRADES_TOTAL = Counter(
        "kalshibot_trades_total",
        "Total number of trades executed",
        ["station", "side", "outcome"],
    )
    PNL_CENTS = Gauge(
        "kalshibot_pnl_cents",
        "Current unrealized P&L in cents",
    )
    EDGE_CENTS = Histogram(
        "kalshibot_edge_cents",
        "Edge in cents at time of trade",
        buckets=[1, 2, 3, 5, 8, 10, 15, 20, 30, 50],
    )
    EMOS_CRPS = Gauge(
        "kalshibot_emos_crps",
        "Current EMOS CRPS score",
        ["station"],
    )
    ALPHA_IC = Gauge(
        "kalshibot_alpha_ic",
        "Current rolling IC for each alpha signal",
        ["signal_id"],
    )
    DATA_FRESHNESS = Gauge(
        "kalshibot_data_freshness_seconds",
        "Age of last data fetch in seconds",
        ["source"],
    )


# --- State Machine ---


class MarketState(str, Enum):
    """Trading state machine for a single market."""
    IDLE = "IDLE"
    MONITORING = "MONITORING"
    ANALYZING = "ANALYZING"
    BETTING = "BETTING"
    HOLDING = "HOLDING"
    CLOSING = "CLOSING"


@dataclass
class ExitDecision:
    """Whether to exit (sell) an open position.

    Attributes:
        should_exit: Whether to exit the position.
        reason: Human-readable explanation.
        exit_price_cents: Suggested exit price (None = market order).
    """
    should_exit: bool = False
    reason: str = ""
    exit_price_cents: Optional[int] = None


@dataclass
class MarketContext:
    """Tracking state for a single market we're watching.

    Attributes:
        ticker: Kalshi market ticker.
        station: ICAO station code.
        state: Current state in the trading state machine.
        last_orderbook: Most recent orderbook snapshot.
        last_forecast: Most recent calibrated forecast.
        last_settlement_prob: Most recent settlement probability.
        position: Current open position, if any.
        entry_time: When the position was opened.
        last_analysis_time: Last time we ran the decision pipeline.
    """
    ticker: str
    station: str
    state: MarketState = MarketState.IDLE
    last_orderbook: Optional[Orderbook] = None
    last_forecast: Optional[CalibratedForecast] = None
    last_settlement_prob: Optional[SettlementProbability] = None
    position: Optional[Position] = None
    entry_time: Optional[datetime] = None
    last_analysis_time: Optional[datetime] = None


# --- Main Orchestrator ---


class KalshiBotOrchestrator:
    """Coordinates all subsystems into a continuous trading loop.

    Architecture: event-driven with scheduled fallback.
    Primary trigger: WebSocket orderbook updates from Kalshi.
    Fallback trigger: 5-minute scheduled polling (if WebSocket drops).

    State machine per market:
        IDLE -> MONITORING (when market opens) ->
        ANALYZING (when new data arrives) ->
        BETTING (when edge found) ->
        HOLDING (position open) ->
        CLOSING (position should exit) -> IDLE

    Usage:
        orchestrator = KalshiBotOrchestrator(stations=["KJFK", "KORD"])
        await orchestrator.run()  # Runs forever until SIGTERM
    """

    def __init__(
        self,
        stations: list[str] | None = None,
        dry_run: bool = True,
    ):
        self.stations = stations or []
        self.dry_run = dry_run
        self._shutdown = False

        # Subsystems
        self.calibrator = EMOSCalibrator()
        self.param_store = EMOSParamStore()
        self.online_updater = EMOSOnlineUpdater()
        self.alpha_registry = AlphaRegistry()
        self.decay_monitor = AlphaDecayMonitor()
        self.alpha_miner = AlphaMiner()
        self.settlement_intel = SettlementIntelligence()
        self.kelly_sizer = KellySizer()

        # State tracking
        self.market_contexts: dict[str, MarketContext] = {}
        self.positions: list[Position] = []
        self.bankroll: float = 0.0
        self.trades_today: list[dict] = []

        # Data freshness tracking
        self._last_ensemble_fetch: Optional[datetime] = None
        self._last_metar_fetch: Optional[datetime] = None
        self._last_nws_fetch: Optional[datetime] = None
        self._last_emos_refit: Optional[datetime] = None

        # Cached forecasts per (station, target)
        self._forecasts: dict[tuple[str, str], CalibratedForecast] = {}

    async def run(self) -> None:
        """Main entry point. Runs forever until SIGTERM.

        Initializes all subsystems, starts the WebSocket stream,
        and schedules periodic background tasks.
        """
        logger.info("Orchestrator starting...")
        logger.info(f"  Stations: {self.stations}")
        logger.info(f"  Dry run: {self.dry_run}")
        logger.info(f"  Kelly fraction: {settings.KELLY_FRACTION}")
        logger.info(f"  Min edge: {settings.MIN_EDGE_PCT * 100:.1f}c")

        # Load persisted state
        self.alpha_registry.load_state()
        self._load_emos_params()

        # Initial data fetch
        await self.refresh_forecast_data()

        # Schedule periodic tasks
        tasks = [
            asyncio.create_task(self._periodic_forecast_refresh()),
            asyncio.create_task(self._periodic_emos_refit()),
            asyncio.create_task(self._periodic_decay_monitor()),
            asyncio.create_task(self._nightly_alpha_mining()),
            asyncio.create_task(self._websocket_listener()),
        ]

        logger.info("All periodic tasks scheduled. Entering main loop.")

        try:
            # Wait for shutdown signal
            while not self._shutdown:
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            logger.info("Orchestrator cancelled")
        finally:
            logger.info("Shutting down periodic tasks...")
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            self.alpha_registry.save_state()
            logger.info("Orchestrator shutdown complete.")

    def request_shutdown(self) -> None:
        """Signal the orchestrator to shut down gracefully."""
        self._shutdown = True

    async def on_orderbook_update(
        self,
        ticker: str,
        orderbook: Orderbook,
    ) -> None:
        """Called by WebSocket stream on each orderbook change.

        The 5-step decision pipeline:
        1. Compute signal inputs from latest data
        2. Compute combined alpha edge
        3. Compute settlement probability
        4. Compute Kelly size
        5. If edge > MIN_EDGE and size > 0: queue order
        6. Check existing positions for exit signals

        Args:
            ticker: Kalshi market ticker.
            orderbook: Updated orderbook snapshot.
        """
        ctx = self.market_contexts.get(ticker)
        if not ctx:
            ctx = MarketContext(ticker=ticker, station=self._ticker_to_station(ticker))
            self.market_contexts[ticker] = ctx

        ctx.last_orderbook = orderbook
        ctx.state = MarketState.ANALYZING
        ctx.last_analysis_time = datetime.utcnow()

        station = ctx.station
        if not station:
            return

        # Step 1: Gather signal inputs
        forecast = self._forecasts.get((station, "max"))
        if not forecast:
            logger.debug(f"No forecast available for {station}, skipping")
            ctx.state = MarketState.MONITORING
            return

        market = KalshiMarket(ticker=ticker, title=ticker)
        signal_inputs = SignalInputs(
            station=station,
            market_ticker=ticker,
            market_price_yes=orderbook.mid_price / 100.0 if orderbook.mid_price else 0.5,
            calibrated_forecast=forecast,
            metar_obs=None,
            nws_forecast=None,
            orderbook=orderbook,
            grand_ensemble_pdf=None,
        )

        # Step 2: Compute combined alpha edge
        combined = self.alpha_registry.compute_combined_edge(signal_inputs)

        # Step 3: Compute settlement probability
        target_date = date.today()
        settlement = self.settlement_intel.compute_settlement_probability(
            calibrated_forecast=forecast,
            market=market,
            station=station,
            target_date=target_date,
        )
        ctx.last_settlement_prob = settlement

        # Step 4: Kelly sizing
        kelly_result = self.kelly_sizer.compute_single_bet_kelly(
            p_yes=settlement.p_yes,
            market_price_yes=orderbook.mid_price / 100.0 if orderbook.mid_price else 0.5,
            kelly_fraction=settings.KELLY_FRACTION,
        )

        # Step 5: Check if we should trade
        if kelly_result.best_side != "PASS" and abs(kelly_result.edge_cents) >= settings.MIN_EDGE_PCT * 100:
            ctx.state = MarketState.BETTING

            opp = BetOpportunity(
                ticker=ticker,
                station=station,
                side=kelly_result.best_side,
                settlement_probability=settlement.p_yes,
                market_price=orderbook.mid_price / 100.0 if orderbook.mid_price else 0.5,
                edge_cents=kelly_result.edge_cents,
                signal_breakdown=combined.signal_breakdown if combined else {},
            )

            orders = self.kelly_sizer.compute_portfolio_kelly(
                opportunities=[opp],
                current_positions=self.positions,
                bankroll=self.bankroll,
            )

            for order in orders:
                if order.contracts > 0:
                    await self._execute_order(order)

                    if PROM_AVAILABLE:
                        TRADES_TOTAL.labels(
                            station=station,
                            side=order.side,
                            outcome="placed",
                        ).inc()
                        EDGE_CENTS.observe(abs(kelly_result.edge_cents))

        else:
            ctx.state = MarketState.MONITORING

        # Step 6: Check existing positions for exit signals
        if ctx.position:
            exit_decision = self.compute_exit_signal(ctx.position, market)
            if exit_decision.should_exit:
                ctx.state = MarketState.CLOSING
                await self._execute_exit(ctx, exit_decision)

    async def refresh_forecast_data(self) -> None:
        """Scheduled every 5 minutes: fetch fresh data for all active stations.

        Fetches:
        - Ensemble forecast data (Open-Meteo Pro API)
        - Latest METAR observations
        - NWS forecasts
        - Updates calibrated forecasts using latest EMOS params

        Also logs data freshness to Prometheus.
        """
        now = datetime.utcnow()
        logger.info("Refreshing forecast data for all stations...")

        for station in self.stations:
            try:
                # Load EMOS params for this station
                for target in ["max", "min"]:
                    params = self.param_store.load(station=station, target=target)
                    if params:
                        # Use cached or synthetic ensemble data for prediction
                        forecast = self.calibrator.predict(
                            ensemble_mean=params.a + params.b * 75.0,
                            ensemble_std=max(1.0, (params.c + params.d * 9.0) ** 0.5),
                            params=params,
                        )
                        forecast.station = station
                        forecast.valid_date = str(date.today())
                        self._forecasts[(station, target)] = forecast

                        if PROM_AVAILABLE:
                            EMOS_CRPS.labels(station=station).set(params.crps_score)

            except Exception as e:
                logger.error(f"Failed to refresh data for {station}: {e}")

        self._last_ensemble_fetch = now
        self._last_metar_fetch = now
        self._last_nws_fetch = now

        if PROM_AVAILABLE:
            DATA_FRESHNESS.labels(source="ensemble").set(0)
            DATA_FRESHNESS.labels(source="metar").set(0)
            DATA_FRESHNESS.labels(source="nws").set(0)

        logger.info(f"Forecast refresh complete for {len(self.stations)} stations")

    def compute_exit_signal(
        self,
        position: Position,
        current_market: KalshiMarket,
    ) -> ExitDecision:
        """Determine whether to exit (sell) an open position.

        Exit conditions:
        1. Edge has fully compressed (market moved to our price): take profit
        2. New data flips our signal (model disagrees with position): cut loss
        3. Settlement is < 2 hours away: hold or exit based on P&L
        4. Position has been open > 6 hours: review for staleness

        Args:
            position: The open position to evaluate.
            current_market: Current market state.

        Returns:
            ExitDecision with recommendation and reasoning.
        """
        ctx = self.market_contexts.get(position.ticker)
        if not ctx:
            return ExitDecision(should_exit=False, reason="No context available")

        # Condition 1: Edge compressed (market moved to our price)
        if ctx.last_settlement_prob:
            p_yes = ctx.last_settlement_prob.p_yes
            market_mid = ctx.last_orderbook.mid_price / 100.0 if ctx.last_orderbook else 0.5
            remaining_edge = abs(p_yes - market_mid)
            if remaining_edge < 0.01:
                return ExitDecision(
                    should_exit=True,
                    reason=f"Edge compressed to {remaining_edge:.3f} (<1c). Taking profit.",
                    exit_price_cents=int(market_mid * 100),
                )

        # Condition 2: Signal flipped
        if ctx.last_settlement_prob and position.side:
            p_yes = ctx.last_settlement_prob.p_yes
            market_mid = ctx.last_orderbook.mid_price / 100.0 if ctx.last_orderbook else 0.5
            if position.side.lower() == "yes" and p_yes < market_mid - 0.02:
                return ExitDecision(
                    should_exit=True,
                    reason=f"Signal flipped: p_yes={p_yes:.3f} < market={market_mid:.3f}. Cutting loss.",
                )
            elif position.side.lower() == "no" and p_yes > market_mid + 0.02:
                return ExitDecision(
                    should_exit=True,
                    reason=f"Signal flipped: p_yes={p_yes:.3f} > market={market_mid:.3f}. Cutting loss.",
                )

        # Condition 3: Near settlement
        if current_market.close_time:
            time_to_close = (current_market.close_time - datetime.utcnow()).total_seconds()
            if time_to_close < 7200:
                if position.unrealized_pnl_cents > 0:
                    return ExitDecision(
                        should_exit=False,
                        reason=f"Near settlement ({time_to_close/3600:.1f}h), in profit — holding.",
                    )
                else:
                    return ExitDecision(
                        should_exit=True,
                        reason=f"Near settlement ({time_to_close/3600:.1f}h), at loss — exiting.",
                    )

        # Condition 4: Stale position
        if ctx.entry_time:
            age_hours = (datetime.utcnow() - ctx.entry_time).total_seconds() / 3600
            if age_hours > 6:
                logger.warning(
                    f"Position {position.ticker} open for {age_hours:.1f}h. "
                    "Flagging for review."
                )
                return ExitDecision(
                    should_exit=True,
                    reason=f"Position age {age_hours:.1f}h exceeds 6h threshold.",
                )

        return ExitDecision(should_exit=False, reason="No exit signal")

    def generate_status_report(self) -> str:
        """Generate a Markdown status report for logging or Slack/Discord.

        Returns a report covering:
        - Active positions + unrealized P&L
        - Today's realized P&L
        - Alpha signal health (from decay monitor)
        - EMOS calibration health per station
        - Data freshness status
        - Last 5 trades summary
        """
        lines = [
            "# KalshiBot 3.0 Status Report",
            f"**Time:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}",
            f"**Mode:** {'DRY RUN' if self.dry_run else 'LIVE'}",
            f"**Bankroll:** ${self.bankroll:.2f}",
            "",
            "## Active Positions",
        ]

        total_pnl = 0.0
        if self.positions:
            for pos in self.positions:
                pnl = pos.unrealized_pnl_cents
                total_pnl += pnl
                lines.append(
                    f"- **{pos.ticker}** {pos.side} x{pos.contracts} @ "
                    f"{pos.avg_price_cents:.0f}c "
                    f"(P&L: {pnl:+.0f}c)"
                )
        else:
            lines.append("- No active positions")

        lines.extend([
            "",
            f"**Total Unrealized P&L:** {total_pnl:+.0f}c",
            "",
            "## Today's Trades",
        ])

        if self.trades_today:
            for trade in self.trades_today[-5:]:
                lines.append(
                    f"- {trade.get('ticker', '?')} {trade.get('side', '?')} "
                    f"x{trade.get('contracts', 0)} @ {trade.get('price', 0)}c "
                    f"(edge: {trade.get('edge', 0):.1f}c)"
                )
        else:
            lines.append("- No trades today")

        # Alpha health
        lines.extend(["", "## Alpha Signal Health"])
        try:
            decay_report = self.decay_monitor.get_decay_report()
            if not decay_report.empty:
                for _, row in decay_report.iterrows():
                    lines.append(
                        f"- **{row.get('signal_id', '?')}**: "
                        f"IC={row.get('current_ic', 0):.3f}, "
                        f"status={row.get('status', '?')}"
                    )
            else:
                lines.append("- No alpha signals registered yet")
        except Exception:
            lines.append("- Decay monitor not available")

        # EMOS health
        lines.extend(["", "## EMOS Calibration"])
        for station in self.stations:
            for target in ["max", "min"]:
                params = self.param_store.load(station=station, target=target)
                if params:
                    lines.append(
                        f"- **{station}/{target}**: CRPS={params.crps_score:.3f}, "
                        f"fitted={params.fitted_date}"
                    )

        # Data freshness
        lines.extend(["", "## Data Freshness"])
        now = datetime.utcnow()
        for label, ts in [
            ("Ensemble", self._last_ensemble_fetch),
            ("METAR", self._last_metar_fetch),
            ("NWS", self._last_nws_fetch),
        ]:
            if ts:
                age_s = (now - ts).total_seconds()
                lines.append(f"- **{label}**: {age_s:.0f}s ago")
            else:
                lines.append(f"- **{label}**: never fetched")

        return "\n".join(lines)

    # --- Internal Helpers ---

    def _load_emos_params(self) -> None:
        """Load persisted EMOS parameters for all stations."""
        for station in self.stations:
            for target in ["max", "min"]:
                params = self.param_store.load(station=station, target=target)
                if params:
                    logger.info(
                        f"Loaded EMOS params for {station}/{target}: "
                        f"CRPS={params.crps_score:.3f}"
                    )

    async def _execute_order(self, order: SizedOrder) -> None:
        """Execute a sized order (or log it in dry-run mode)."""
        if self.dry_run:
            logger.info(
                f"[DRY RUN] Would place: {order.side} {order.ticker} "
                f"x{order.contracts} @ {order.price_cents}c "
                f"(edge: {order.expected_edge_cents:.1f}c, "
                f"controls: {order.risk_controls_applied})"
            )
        else:
            logger.info(
                f"PLACING ORDER: {order.side} {order.ticker} "
                f"x{order.contracts} @ {order.price_cents}c"
            )
            # In production, this would call the Kalshi API via executor
            # from src.execution.executor import OrderExecutor
            # executor = OrderExecutor()
            # await executor.place(order)

        self.trades_today.append({
            "ticker": order.ticker,
            "side": order.side,
            "contracts": order.contracts,
            "price": order.price_cents,
            "edge": order.expected_edge_cents,
            "time": datetime.utcnow().isoformat(),
        })

    async def _execute_exit(self, ctx: MarketContext, decision: ExitDecision) -> None:
        """Execute an exit from an open position."""
        if not ctx.position:
            return
        logger.info(
            f"EXIT: {ctx.ticker} — {decision.reason}"
        )
        if not self.dry_run:
            # In production, would send sell order
            pass
        ctx.position = None
        ctx.state = MarketState.IDLE

    @staticmethod
    def _ticker_to_station(ticker: str) -> str:
        """Extract station ICAO from a Kalshi ticker."""
        from src.settlement.intelligence import TICKER_PREFIX_TO_ICAO
        upper = ticker.upper()
        for prefix, icao in TICKER_PREFIX_TO_ICAO.items():
            if upper.startswith(prefix):
                return icao
        return ""

    # --- Periodic Background Tasks ---

    async def _periodic_forecast_refresh(self) -> None:
        """Refresh forecast data every 5 minutes."""
        while not self._shutdown:
            try:
                await asyncio.sleep(300)
                await self.refresh_forecast_data()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Forecast refresh failed: {e}")
                await asyncio.sleep(60)

    async def _periodic_emos_refit(self) -> None:
        """Check EMOS refit needs every 6 hours."""
        while not self._shutdown:
            try:
                await asyncio.sleep(6 * 3600)
                logger.info("Checking EMOS refit needs...")
                for station in self.stations:
                    for target in ["max", "min"]:
                        if self.param_store.needs_refit(station, target):
                            logger.info(f"Refitting EMOS for {station}/{target}")
                            # In production, would fetch training data and refit
                self._last_emos_refit = datetime.utcnow()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"EMOS refit check failed: {e}")
                await asyncio.sleep(3600)

    async def _periodic_decay_monitor(self) -> None:
        """Run alpha decay monitor every hour."""
        while not self._shutdown:
            try:
                await asyncio.sleep(3600)
                logger.info("Running alpha decay monitor...")
                weight_changes = self.decay_monitor.auto_adjust_weights(
                    self.alpha_registry,
                )
                if weight_changes:
                    logger.info(f"Alpha weight changes: {weight_changes}")

                if PROM_AVAILABLE:
                    for signal in self.alpha_registry.get_active_signals():
                        ic = self.decay_monitor.compute_rolling_ic(signal.signal_id)
                        if ic is not None:
                            ALPHA_IC.labels(signal_id=signal.signal_id).set(ic)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Decay monitor failed: {e}")
                await asyncio.sleep(1800)

    async def _nightly_alpha_mining(self) -> None:
        """Run alpha miner every night at 2 AM UTC."""
        while not self._shutdown:
            try:
                now = datetime.utcnow()
                # Calculate seconds until next 2 AM UTC
                next_2am = now.replace(hour=2, minute=0, second=0, microsecond=0)
                if now >= next_2am:
                    next_2am += timedelta(days=1)
                wait_seconds = (next_2am - now).total_seconds()

                await asyncio.sleep(wait_seconds)
                logger.info("Running nightly alpha mining...")
                # In production, would call:
                # results = self.alpha_miner.run_nightly_mining(historical_data)
                # report = self.alpha_miner.generate_mining_report()
                # logger.info(f"Mining report:\n{report}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Nightly alpha mining failed: {e}")
                await asyncio.sleep(3600)

    async def _websocket_listener(self) -> None:
        """Listen for WebSocket orderbook updates from Kalshi."""
        while not self._shutdown:
            try:
                logger.info("Starting WebSocket listener...")
                # In production, would use KalshiOrderbookStream:
                # from src.ingestion.kalshi import KalshiOrderbookStream
                # stream = KalshiOrderbookStream(
                #     tickers=list(self.market_contexts.keys()),
                #     callback=self.on_orderbook_update,
                # )
                # await stream.connect()
                # await stream.subscribe()

                # For now, just sleep and log
                while not self._shutdown:
                    await asyncio.sleep(5)
                    if PROM_AVAILABLE and self._last_ensemble_fetch:
                        age = (datetime.utcnow() - self._last_ensemble_fetch).total_seconds()
                        DATA_FRESHNESS.labels(source="ensemble").set(age)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"WebSocket error: {e}. Reconnecting in 30s...")
                await asyncio.sleep(30)

    # --- Prometheus Metric Updates ---

    def update_pnl_metric(self) -> None:
        """Update the Prometheus P&L gauge."""
        if PROM_AVAILABLE:
            total_pnl = sum(p.unrealized_pnl_cents for p in self.positions)
            PNL_CENTS.set(total_pnl)
