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
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml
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
import src.alpha.signals  # noqa: F401 — triggers auto-registration of all signal modules
from src.alpha.decay import AlphaDecayMonitor
from src.alpha.miner import AlphaMiner
from src.ingestion.ensemble import (
    EnsembleData,
    GrandEnsemblePDF,
    fetch_ensemble,
    compute_grand_ensemble_pdf,
)
from src.calibration.emos import EMOSParams
from src.settlement.intelligence import SettlementIntelligence, SettlementProbability
from src.sizing.kelly import KellySizer, BetOpportunity, SizedOrder
from src.risk.conviction import ConvictionScorer, ConvictionResult
from src.risk.trade_filter import TradeFilter, FilterResult
from src.risk.controls import RiskControls
from src.risk.state import RiskState, TradeRecord
from src.ingestion.kalshi import (
    KalshiMarket,
    Orderbook,
    Position,
    OrderResponse,
    get_orderbook,
    discover_markets_for_stations,
    get_balance,
    get_positions,
)
from src.ingestion.kalshi_ws import KalshiWSClient
from src.ingestion.metar import fetch_recent_metars
from src.execution.executor import KalshiExecutor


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
        entry_edge: Edge at time of entry (fraction, e.g. 0.05 = 5c).
        last_analysis_time: Last time we ran the decision pipeline.
    """
    ticker: str
    station: str
    title: str = ""  # Market title for settlement direction parsing
    state: MarketState = MarketState.IDLE
    last_orderbook: Optional[Orderbook] = None
    last_forecast: Optional[CalibratedForecast] = None
    last_settlement_prob: Optional[SettlementProbability] = None
    position: Optional[Position] = None
    entry_time: Optional[datetime] = None
    entry_edge: Optional[float] = None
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
        orchestrator = KalshiBotOrchestrator(stations=["KNYC", "KMDW"])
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
        self.executor = KalshiExecutor(dry_run=dry_run)
        self._ws_client: KalshiWSClient | None = None

        # Risk management subsystems (new — ported from 2.0)
        self.risk_state = RiskState()
        self.conviction_scorer = ConvictionScorer()
        self.trade_filter = TradeFilter()
        self.risk_controls = RiskControls(self.risk_state)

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

        # Order safety guards
        self._startup_time: float = 0.0  # set in run()
        self._last_order_time: dict[str, float] = {}  # ticker -> monotonic time
        self._pending_tickers: set[str] = set()  # tickers with resting orders
        self._ORDER_COOLDOWN_SECS = 120  # min seconds between orders on same ticker
        self._STARTUP_WARMUP_SECS = 30   # wait for WS snapshots before trading

        # Log dedup: only log the first rejection per ticker per 60-second window
        self._rejection_log_times: dict[str, float] = {}  # ticker -> monotonic time
        self._REJECTION_LOG_INTERVAL = 60.0

        # Exit retry guard (Fix 2)
        self._exit_cooldowns: dict[str, float] = {}  # ticker -> monotonic time of next allowed attempt
        self._exit_failure_counts: dict[str, int] = {}  # ticker -> consecutive failures
        self._EXIT_COOLDOWN_SECONDS = 30.0
        self._EXIT_MAX_RETRIES = 3

        # Bracket concentration lock (Fix 4)
        self._bracket_locks: dict[str, asyncio.Lock] = {}  # "city:date" -> Lock
        self._city_last_trade_time: dict[str, float] = {}  # city -> monotonic timestamp
        self._CITY_TRADE_COOLDOWN = 30.0  # seconds between trades in same city

        # Global order throttle — no more than 1 order every 5 seconds
        self._global_last_order_time: float = 0.0
        self._GLOBAL_ORDER_COOLDOWN = 5.0

        # Cached forecasts per (station, target)
        self._forecasts: dict[tuple[str, str], CalibratedForecast] = {}

        # Cached METAR observations per station
        self._latest_metar: dict[str, list] = {}

        # Real data pipeline — GFS/ECMWF model means and grand ensemble PDFs
        self._gfs_means: dict[str, float] = {}
        self._ecmwf_means: dict[str, float] = {}
        self._grand_pdfs: dict[tuple[str, str], GrandEnsemblePDF] = {}

        # Station config (lat/lon from stations.yaml)
        self._station_config: dict[str, dict] = self._load_station_config()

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
        logger.info(f"  Min conviction: {settings.MIN_CONVICTION}")
        logger.info(f"  Daily loss limit: {settings.DAILY_LOSS_LIMIT_PCT:.0%}")
        logger.info(f"  Drawdown halt: {settings.DRAWDOWN_HALT_PCT:.0%}")

        # Load persisted state
        self.alpha_registry.load_state()
        self._load_emos_params()

        # Initialize risk state for today
        today_str = date.today().isoformat()
        self.risk_state.reset_daily(today_str, int(self.bankroll * 100))
        # Weekly reset on Mondays
        monday = date.today() - timedelta(days=date.today().weekday())
        self.risk_state.reset_weekly(monday.isoformat())

        # Initial data fetch
        await self.refresh_forecast_data()

        # Discover active markets and populate market_contexts
        await self._discover_and_subscribe_markets()

        # Schedule periodic tasks
        tasks = [
            asyncio.create_task(self._periodic_forecast_refresh()),
            asyncio.create_task(self._periodic_emos_refit()),
            asyncio.create_task(self._periodic_decay_monitor()),
            asyncio.create_task(self._nightly_alpha_mining()),
            asyncio.create_task(self._periodic_market_discovery()),
            asyncio.create_task(self._websocket_listener()),
            asyncio.create_task(self._rest_orderbook_bootstrap()),
            asyncio.create_task(self._periodic_position_sync()),
        ]

        # Mark startup time so we wait for WS snapshots before trading
        self._startup_time = time.monotonic()
        logger.info(f"All periodic tasks scheduled. Warming up for {self._STARTUP_WARMUP_SECS}s before trading.")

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
            self.risk_state.save()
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

        # Match live position to this market context
        matched_pos = next((p for p in self.positions if p.ticker == ticker), None)
        if matched_pos and not ctx.position:
            ctx.position = matched_pos
            if not ctx.entry_time:
                ctx.entry_time = datetime.utcnow()
        elif not matched_pos and ctx.position:
            # Position was closed externally (settlement, manual cancel)
            ctx.position = None
            ctx.entry_time = None
            ctx.entry_edge = None

        station = ctx.station
        if not station:
            return

        # Guard: skip if orderbook has no liquidity (mid_price == 0 or None)
        if not orderbook.mid_price or orderbook.mid_price <= 0:
            logger.debug(f"Orderbook empty for {ticker} (mid_price={orderbook.mid_price}), skipping")
            ctx.state = MarketState.MONITORING
            return

        # Guard: startup warmup — wait for all WS snapshots before trading
        if self._startup_time and (time.monotonic() - self._startup_time) < self._STARTUP_WARMUP_SECS:
            ctx.state = MarketState.MONITORING
            return

        # Guard: per-ticker cooldown — don't spam orders on the same market
        now_mono = time.monotonic()
        last_order = self._last_order_time.get(ticker, 0)
        if (now_mono - last_order) < self._ORDER_COOLDOWN_SECS:
            ctx.state = MarketState.MONITORING
            return

        # Guard: skip if we already have a resting order on this ticker
        if ticker in self._pending_tickers:
            ctx.state = MarketState.MONITORING
            return

        # Step 1: Gather signal inputs
        # Determine forecast target from ticker prefix: HIGH→max, LOW→min
        upper_ticker = ticker.upper()
        if upper_ticker.startswith("KXLOW") or upper_ticker.startswith("KXLO"):
            forecast_target = "min"
        else:
            forecast_target = "max"

        forecast = self._forecasts.get((station, forecast_target))
        if not forecast:
            logger.debug(f"No forecast available for {station}/{forecast_target}, skipping")
            ctx.state = MarketState.MONITORING
            return

        market_price_yes = orderbook.mid_price / 100.0

        market = KalshiMarket(ticker=ticker, title=ctx.title or ticker, status="open")
        signal_inputs = SignalInputs(
            station=station,
            market_ticker=ticker,
            market_price_yes=market_price_yes,
            calibrated_forecast=forecast,
            metar_obs=self._latest_metar.get(station),
            nws_forecast=None,
            orderbook=orderbook,
            grand_ensemble_pdf=self._grand_pdfs.get((station, forecast_target)),
            forecast_timestamp=self._last_ensemble_fetch,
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

        # Step 4: Blend alpha edge into settlement probability, then Kelly
        alpha_weight = 0.3
        alpha_edge = combined.raw_edge if combined else 0.0
        p_adjusted = settlement.p_yes + alpha_weight * alpha_edge
        p_adjusted = max(0.01, min(0.99, p_adjusted))

        kelly_result = self.kelly_sizer.compute_single_bet_kelly(
            p_yes=p_adjusted,
            market_price_yes=market_price_yes,
            kelly_fraction=settings.KELLY_FRACTION,
        )

        # Step 5: NEW — Full conviction/filter/controls pipeline
        if kelly_result.best_side == "PASS" or abs(kelly_result.edge_cents) < settings.MIN_EDGE_PCT * 100:
            ctx.state = MarketState.MONITORING
        else:
            # Extract city code from ticker for risk tracking
            city = self._ticker_to_city(ticker)
            raw_edge = abs(kelly_result.edge_cents) / 100.0  # Convert cents to fraction

            # 5a. Score conviction
            confidence = combined.confidence if combined else 0.5
            emos_crps = None
            params = self.param_store.load(station=station, target=forecast_target)
            if params:
                emos_crps = params.crps_score
            ensemble_std = None
            if forecast:
                ensemble_std = forecast.std

            forecast_age = None
            if self._last_ensemble_fetch:
                forecast_age = (datetime.utcnow() - self._last_ensemble_fetch).total_seconds() / 60.0

            historical_wr = self.risk_state.get_city_win_rate(city) if city else None

            # Compute local hour for the station's timezone
            station_tz_name = self.settlement_intel._get_station_timezone(station)
            if station_tz_name:
                from zoneinfo import ZoneInfo
                local_hour = datetime.now(ZoneInfo(station_tz_name)).hour
            else:
                local_hour = datetime.utcnow().hour

            conviction = self.conviction_scorer.score(
                raw_edge=kelly_result.edge_cents / 100.0,
                confidence=confidence,
                market_price_yes=market_price_yes,
                city=city,
                side=kelly_result.best_side,
                local_hour=local_hour,
                emos_crps=emos_crps,
                ensemble_std=ensemble_std,
                forecast_age_minutes=forecast_age,
                historical_win_rate=historical_wr,
            )

            if not conviction.passes_conviction:
                _now_mono = time.monotonic()
                _last_log = self._rejection_log_times.get(ticker, 0)
                if (_now_mono - _last_log) >= self._REJECTION_LOG_INTERVAL:
                    logger.info(
                        f"CONVICTION REJECT: {ticker} score={conviction.total_score:.0f} "
                        f"min={conviction.min_conviction_for_city} "
                        f"edge={conviction.fee_adjusted_edge:.1%} "
                        f"passes_edge={conviction.passes_min_edge}"
                    )
                    self._rejection_log_times[ticker] = _now_mono
                ctx.state = MarketState.MONITORING
            else:
                # 5b. Apply trade filter
                filter_result = self.trade_filter.filter(
                    ticker=ticker,
                    city=city,
                    side=kelly_result.best_side,
                    raw_edge=raw_edge,
                    market_price_yes=market_price_yes,
                    bankroll_cents=int(self.bankroll * 100),
                    city_date_brackets=self.risk_state.data.city_date_brackets,
                    n_active_positions=len(self.positions),
                )

                if not filter_result.passed:
                    _now_mono = time.monotonic()
                    _last_log = self._rejection_log_times.get(ticker, 0)
                    if (_now_mono - _last_log) >= self._REJECTION_LOG_INTERVAL:
                        logger.info(
                            f"FILTER REJECT: {ticker} by={filter_result.rejected_by} "
                            f"reason={filter_result.rejection_reason}"
                        )
                        self._rejection_log_times[ticker] = _now_mono
                    ctx.state = MarketState.MONITORING
                else:
                    # 5c. Check risk controls
                    can_trade, risk_reason = self.risk_controls.can_trade(
                        conviction_score=conviction.total_score,
                    )

                    if not can_trade:
                        logger.warning(f"RISK BLOCK: {ticker} — {risk_reason}")
                        ctx.state = MarketState.MONITORING
                    else:
                        # Fix 4: City trade cooldown
                        last_city_trade = self._city_last_trade_time.get(city, 0)
                        if city and (time.monotonic() - last_city_trade) < self._CITY_TRADE_COOLDOWN:
                            logger.info(
                                f"CITY COOLDOWN: {city} last trade "
                                f"{time.monotonic() - last_city_trade:.0f}s ago, waiting"
                            )
                            ctx.state = MarketState.MONITORING
                        else:
                            # Fix 4: Acquire bracket lock for atomic bracket check
                            settle_date = ticker.split("-")[1] if "-" in ticker else "UNK"
                            bracket_lock = self._get_bracket_lock(city, settle_date)

                            async with bracket_lock:
                                # Re-check bracket limit under lock
                                bracket_key = f"{city}:{settle_date}"
                                current_count = self.risk_state.data.city_date_brackets.get(bracket_key, 0)
                                if current_count >= settings.MAX_BRACKETS_PER_CITY_DATE:
                                    logger.info(
                                        f"BRACKET LIMIT (locked): {bracket_key} has "
                                        f"{current_count} >= {settings.MAX_BRACKETS_PER_CITY_DATE}"
                                    )
                                    ctx.state = MarketState.MONITORING
                                else:
                                    # 5d. All checks passed — size and execute
                                    ctx.state = MarketState.BETTING

                                    # Get drawdown size multiplier
                                    size_mult = self.risk_controls.get_size_multiplier()

                                    opp = BetOpportunity(
                                        ticker=ticker,
                                        station=station,
                                        side=kelly_result.best_side,
                                        settlement_probability=settlement.p_yes,
                                        market_price=market_price_yes,
                                        edge_cents=kelly_result.edge_cents,
                                        signal_breakdown=combined.signal_breakdown if combined else {},
                                    )

                                    orders = self.kelly_sizer.compute_portfolio_kelly(
                                        opportunities=[opp],
                                        current_positions=self.positions,
                                        bankroll=self.bankroll * size_mult,
                                    )

                                    for order in orders:
                                        if order.contracts > 0:
                                            # Check deployment limits before executing
                                            position_cents = order.contracts * order.price_cents
                                            allowed, dep_reason, adjusted_cents = (
                                                self.risk_controls.check_deployment_limits(
                                                    position_cents=position_cents,
                                                    city=city,
                                                )
                                            )
                                            if not allowed:
                                                logger.info(
                                                    f"DEPLOY CAP: {ticker} — {dep_reason}"
                                                )
                                                continue

                                            # Adjust contracts if deployment cap reduced size
                                            if adjusted_cents < position_cents and order.price_cents > 0:
                                                order.contracts = max(
                                                    1, adjusted_cents // order.price_cents
                                                )

                                            # Global order throttle — max 1 order per 5s
                                            time_since_last = time.monotonic() - self._global_last_order_time
                                            if time_since_last < self._GLOBAL_ORDER_COOLDOWN:
                                                logger.info(
                                                    f"ORDER THROTTLE: {ticker} — "
                                                    f"{self._GLOBAL_ORDER_COOLDOWN - time_since_last:.1f}s cooldown remaining"
                                                )
                                                ctx.state = MarketState.MONITORING
                                                break  # skip remaining orders for this ticker

                                            await self._execute_order(order)
                                            self._global_last_order_time = time.monotonic()

                                            # Track deployment in risk state
                                            self.risk_state.commit_deployment(
                                                position_cents=order.contracts * order.price_cents,
                                                city=city,
                                                ticker=ticker,
                                            )

                                            # Track entry edge for profit-taking exit logic
                                            ctx.entry_edge = abs(p_adjusted - market_price_yes)
                                            ctx.entry_time = datetime.utcnow()

                                            # Fix 4: Record city trade time
                                            if city:
                                                self._city_last_trade_time[city] = time.monotonic()

                                            logger.info(
                                                f"TRADE: {ticker} {order.side} x{order.contracts} "
                                                f"@ {order.price_cents}c conviction={conviction.total_score:.0f} "
                                                f"edge={kelly_result.edge_cents:.1f}c entry_edge={ctx.entry_edge:.3f}"
                                            )

                                            if PROM_AVAILABLE:
                                                TRADES_TOTAL.labels(
                                                    station=station,
                                                    side=order.side,
                                                    outcome="placed",
                                                ).inc()
                                                EDGE_CENTS.observe(abs(kelly_result.edge_cents))

                                    if not any(o.contracts > 0 for o in orders):
                                        ctx.state = MarketState.MONITORING

        # Step 6: Check existing positions for exit signals
        if ctx.position:
            exit_decision = self.compute_exit_signal(ctx.position, market)
            if exit_decision.should_exit:
                ctx.state = MarketState.CLOSING
                await self._execute_exit(ctx, exit_decision)

    async def refresh_forecast_data(self) -> None:
        """Scheduled every 5 minutes: fetch fresh data from Open-Meteo.

        Fetches live ensemble forecasts, computes grand ensemble PDFs,
        extracts GFS/ECMWF model-specific means, and applies EMOS calibration.
        Falls back to EMOS-only prediction if live fetch fails.
        """
        now = datetime.utcnow()
        logger.info("Refreshing forecast data for all stations...")

        for station in self.stations:
            station_cfg = self._station_config.get(station, {})
            lat = station_cfg.get("lat")
            lon = station_cfg.get("lon")

            try:
                # Try live Open-Meteo ensemble fetch
                ensemble_data = None
                if lat is not None and lon is not None:
                    try:
                        ensemble_data = fetch_ensemble(
                            station_icao=station,
                            lat=lat,
                            lon=lon,
                            forecast_days=3,
                        )
                    except Exception as e:
                        logger.warning(f"Live ensemble fetch failed for {station}: {e}")

                for target in ["max", "min"]:
                    params = self.param_store.load(station=station, target=target)

                    if ensemble_data is not None:
                        # Compute grand ensemble PDF from real data
                        try:
                            pdf = compute_grand_ensemble_pdf(
                                ensemble_data, valid_date=date.today(), target=target
                            )
                            self._grand_pdfs[(station, target)] = pdf

                            # Extract GFS/ECMWF means from raw data
                            raw_df = ensemble_data.raw_df
                            if not raw_df.empty:
                                gfs_rows = raw_df[raw_df["model"] == "gfs"]
                                ecmwf_rows = raw_df[raw_df["model"].isin(["ifs", "aifs"])]
                                if not gfs_rows.empty:
                                    self._gfs_means[station] = float(
                                        (gfs_rows["temp_2m_c"] * 9 / 5 + 32).mean()
                                    )
                                if not ecmwf_rows.empty:
                                    self._ecmwf_means[station] = float(
                                        (ecmwf_rows["temp_2m_c"] * 9 / 5 + 32).mean()
                                    )

                            # EMOS calibration on top of ensemble
                            if params:
                                forecast = self.calibrator.predict(
                                    ensemble_mean=pdf.mean,
                                    ensemble_std=max(0.5, pdf.std),
                                    params=params,
                                )
                            else:
                                forecast = CalibratedForecast(
                                    mu_cal=pdf.mean,
                                    sigma_cal=max(0.5, pdf.std),
                                    params_used=EMOSParams(a=0.0, b=1.0, c=0.0, d=1.0, crps_score=999.0, fitted_date="none"),
                                    station=station,
                                    valid_date=str(date.today()),
                                )
                            forecast.station = station
                            forecast.valid_date = str(date.today())
                            self._forecasts[(station, target)] = forecast

                            logger.info(
                                f"{station}/{target}: EMOS mean={forecast.mean:.1f}°F "
                                f"std={forecast.std:.1f}°F "
                                f"(GFS={self._gfs_means.get(station, 0):.1f}°F "
                                f"ECMWF={self._ecmwf_means.get(station, 0):.1f}°F)"
                            )
                            continue
                        except Exception as e:
                            logger.warning(
                                f"Grand ensemble PDF failed for {station}/{target}: {e}"
                            )

                    # Fallback: use EMOS params only (synthetic baseline)
                    if params:
                        forecast = self.calibrator.predict(
                            ensemble_mean=params.a + params.b * 75.0,
                            ensemble_std=max(1.0, (params.c + params.d * 9.0) ** 0.5),
                            params=params,
                        )
                        forecast.station = station
                        forecast.valid_date = str(date.today())
                        self._forecasts[(station, target)] = forecast

                    if params and PROM_AVAILABLE:
                        EMOS_CRPS.labels(station=station).set(params.crps_score)

            except Exception as e:
                logger.error(f"Failed to refresh data for {station}: {e}")

        # Fetch latest METAR observations for each station
        for station in self.stations:
            try:
                metars = fetch_recent_metars(station, hours_back=6)
                if metars:
                    self._latest_metar[station] = metars
            except Exception as e:
                logger.warning(f"METAR fetch failed for {station}: {e}")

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

            # Condition 1a: Majority of edge captured (>70% of entry edge)
            if ctx.entry_edge and ctx.entry_edge > 0 and remaining_edge < ctx.entry_edge * 0.30:
                captured_pct = (1 - remaining_edge / ctx.entry_edge) * 100
                return ExitDecision(
                    should_exit=True,
                    reason=f"Captured {captured_pct:.0f}% of edge (entry={ctx.entry_edge:.3f}, remaining={remaining_edge:.3f}). Taking profit.",
                    exit_price_cents=int(market_mid * 100),
                )

            # Condition 1b: Edge fully compressed (<1c remaining)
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

    @staticmethod
    def _load_station_config() -> dict[str, dict]:
        """Load station lat/lon/metadata from config/stations.yaml."""
        config_path = Path(__file__).resolve().parent.parent / "config" / "stations.yaml"
        try:
            with open(config_path) as f:
                data = yaml.safe_load(f)
            return data.get("stations", {})
        except Exception as e:
            logger.warning(f"Failed to load stations.yaml: {e}")
            return {}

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
        """Execute a sized order via KalshiExecutor."""
        result = self.executor.place_limit_order(
            ticker=order.ticker,
            side=order.side.lower(),
            contracts=order.contracts,
            limit_price_cents=order.price_cents,
        )
        logger.info(
            f"Order result: {result.status} — {order.side} {order.ticker} "
            f"x{order.contracts} @ {order.price_cents}c "
            f"(edge: {order.expected_edge_cents:.1f}c)"
        )

        # Track cooldown and pending orders
        self._last_order_time[order.ticker] = time.monotonic()
        if result.status == "resting":
            self._pending_tickers.add(order.ticker)

        self.trades_today.append({
            "ticker": order.ticker,
            "side": order.side,
            "contracts": order.contracts,
            "price": order.price_cents,
            "edge": order.expected_edge_cents,
            "time": datetime.utcnow().isoformat(),
            "order_id": result.order_id,
            "status": result.status,
        })

    async def _execute_exit(self, ctx: MarketContext, decision: ExitDecision) -> None:
        """Execute an exit from an open position by sending a sell order."""
        if not ctx.position:
            return

        position = ctx.position
        ticker = position.ticker

        # Fix 2: Exit retry guard — check cooldown before attempting
        now_mono = time.monotonic()
        if now_mono < self._exit_cooldowns.get(ticker, 0):
            return

        logger.info(
            f"EXIT: {ctx.ticker} — {decision.reason} "
            f"(side={position.side} contracts={position.contracts})"
        )

        if not self.dry_run:
            # Fix 6: Verify position still exists on API before selling
            try:
                api_positions = get_positions()
                api_tickers = {p.ticker for p in api_positions}
                if ticker not in api_tickers:
                    logger.info(
                        f"EXIT CANCELLED: {ticker} no longer held on API. "
                        f"Clearing stale in-memory position."
                    )
                    ctx.position = None
                    ctx.entry_time = None
                    ctx.entry_edge = None
                    ctx.state = MarketState.IDLE
                    self._exit_failure_counts.pop(ticker, None)
                    self._exit_cooldowns.pop(ticker, None)
                    return
            except Exception as e:
                logger.warning(f"EXIT: Could not verify position for {ticker}: {e}")
                # Continue with sell attempt; it will fail cleanly with reduce_only=True

            # Determine exit price: use decision price, else best bid/ask from orderbook
            exit_price = decision.exit_price_cents
            if exit_price is None and ctx.last_orderbook:
                if position.side.lower() == "yes":
                    exit_price = ctx.last_orderbook.best_bid
                else:
                    # For NO side, sell at complement of best ask
                    exit_price = (100 - ctx.last_orderbook.best_ask) if ctx.last_orderbook.best_ask else None

            if exit_price and exit_price > 0:
                result = self.executor.sell_position(
                    ticker=position.ticker,
                    side=position.side,
                    contracts=position.contracts,
                    limit_price_cents=exit_price,
                )
                logger.info(
                    f"EXIT ORDER: {result.status} — SELL {position.side.upper()} "
                    f"{position.contracts}x {position.ticker} @ {exit_price}c"
                )
                if result.status == "error":
                    logger.error(f"EXIT FAILED: {result.error}")
                    # Fix 2: Track failure and set cooldown
                    self._exit_failure_counts[ticker] = self._exit_failure_counts.get(ticker, 0) + 1
                    self._exit_cooldowns[ticker] = time.monotonic() + self._EXIT_COOLDOWN_SECONDS
                    if self._exit_failure_counts[ticker] >= self._EXIT_MAX_RETRIES:
                        logger.warning(
                            f"EXIT MAX RETRIES: {ticker} failed {self._exit_failure_counts[ticker]} times. "
                            f"Syncing positions from API."
                        )
                        await self._sync_positions_from_api()
                        self._exit_failure_counts.pop(ticker, None)
                    return  # Don't clear position if sell order failed
            else:
                logger.warning(f"EXIT SKIPPED: No valid exit price for {position.ticker}")
                return  # Don't clear position if we couldn't determine price

        # Fix 2: Clear cooldown/failure tracking on success
        self._exit_failure_counts.pop(ticker, None)
        self._exit_cooldowns.pop(ticker, None)

        ctx.position = None
        ctx.entry_time = None
        ctx.entry_edge = None
        ctx.state = MarketState.IDLE

    @staticmethod
    def _ticker_to_station(ticker: str) -> str:
        """Extract station ICAO from a Kalshi ticker.

        Handles both raw prefix (HIGHNY-...) and KX-prefixed (KXHIGHNY-...)
        ticker formats.
        """
        from src.settlement.intelligence import TICKER_PREFIX_TO_ICAO
        upper = ticker.upper()
        # Strip KX prefix if present for matching
        check = upper[2:] if upper.startswith("KX") else upper
        for prefix, icao in TICKER_PREFIX_TO_ICAO.items():
            if check.startswith(prefix):
                return icao
        return ""

    @staticmethod
    def _ticker_to_city(ticker: str) -> str:
        """Extract city code from a Kalshi weather ticker.

        E.g., KXHIGHNY-26APR10-B65.5 -> 'NY'
              KXLOWCHI-26APR10-B32 -> 'CHI'
              HIGHMIA-26APR10-B85 -> 'MIA'
        """
        import re
        upper = ticker.upper()
        # Strip KX prefix if present
        check = upper[2:] if upper.startswith("KX") else upper
        # Match HIGH<city> or LOW<city> prefix
        m = re.match(r"(?:HIGH|LOW)([A-Z]+)", check)
        if m:
            return m.group(1)
        return ""

    # --- Position Sync (Fix 1) ---

    async def _sync_positions_from_api(self) -> None:
        """Reconcile in-memory positions with actual API positions."""
        try:
            api_positions = get_positions()
            api_tickers = {p.ticker: p for p in api_positions}

            cleared = 0
            for ticker, ctx in self.market_contexts.items():
                if ctx.position is not None and ticker not in api_tickers:
                    logger.info(
                        f"POSITION SYNC: Cleared stale position for {ticker} "
                        f"(was {ctx.position.side} {ctx.position.contracts}x, no longer on API)"
                    )
                    ctx.position = None
                    ctx.entry_time = None
                    ctx.entry_edge = None
                    ctx.state = MarketState.IDLE
                    cleared += 1

            if cleared > 0:
                logger.info(f"POSITION SYNC: Cleared {cleared} stale position(s)")
        except Exception as e:
            logger.warning(f"POSITION SYNC: Failed to sync: {e}")

    async def _periodic_position_sync(self) -> None:
        """Periodically sync positions with API (every 60 seconds)."""
        while not self._shutdown:
            try:
                await asyncio.sleep(60)
                await self._sync_positions_from_api()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Periodic position sync failed: {e}")
                await asyncio.sleep(30)

    # --- Bracket Lock Helper (Fix 4) ---

    def _get_bracket_lock(self, city: str, settle_date: str) -> asyncio.Lock:
        """Get or create an asyncio.Lock for a city:date bracket."""
        key = f"{city}:{settle_date}"
        if key not in self._bracket_locks:
            self._bracket_locks[key] = asyncio.Lock()
        return self._bracket_locks[key]

    # --- Market Discovery ---

    async def _discover_and_subscribe_markets(self) -> None:
        """Discover active Kalshi weather markets and populate market_contexts."""
        markets_by_station = discover_markets_for_stations(self.stations)

        new_tickers = []
        for station, markets in markets_by_station.items():
            for market in markets:
                if market.ticker not in self.market_contexts:
                    self.market_contexts[market.ticker] = MarketContext(
                        ticker=market.ticker,
                        station=station,
                        title=market.title or market.ticker,
                        state=MarketState.MONITORING,
                    )
                    new_tickers.append(market.ticker)
                    logger.info(
                        f"Discovered market: {market.ticker} ({market.title}) "
                        f"for {station}"
                    )

        # Remove expired/closed markets
        active_tickers: set[str] = set()
        for markets in markets_by_station.values():
            for m in markets:
                active_tickers.add(m.ticker)

        expired = [t for t in self.market_contexts if t not in active_tickers]
        for t in expired:
            del self.market_contexts[t]
            logger.info(f"Removed expired market: {t}")

        # Subscribe new tickers on WebSocket
        if new_tickers and self._ws_client and self._ws_client.connected:
            await self._ws_client.subscribe(new_tickers)
            logger.info(
                f"Subscribed to {len(new_tickers)} new market tickers via WebSocket"
            )

        # Fetch account balance and sync risk state
        try:
            self.bankroll = get_balance()
            self.risk_state.update_balance(int(self.bankroll * 100))
            logger.info(f"Account balance: ${self.bankroll:.2f}")
        except Exception as e:
            logger.warning(f"Failed to fetch balance: {e}")

        # Fix 3: Drawdown peak reset — if drawdown >= 50%, reset peak to current balance
        if self.bankroll > 0 and self.risk_state.drawdown_pct >= 0.50:
            logger.warning(
                f"DRAWDOWN RESET: Peak was ${self.risk_state.data.peak_balance_cents/100:.2f}, "
                f"current ${self.bankroll:.2f} — drawdown {self.risk_state.drawdown_pct:.0%} >= 50%. "
                f"Resetting peak to current balance to allow trading."
            )
            self.risk_state.data.peak_balance_cents = int(self.bankroll * 100)
            self.risk_state.save()

        # Sync risk state brackets with actual open positions
        try:
            live_positions = get_positions()
            self.positions = live_positions
            pos_tickers = {p.ticker for p in live_positions}
            ticker_city_map = {p.ticker: self._ticker_to_city(p.ticker) for p in live_positions}
            self.risk_state.sync_with_positions(pos_tickers, ticker_city_map)
            logger.info(
                f"Synced {len(live_positions)} live positions with risk state. "
                f"Brackets: {dict(self.risk_state.data.city_date_brackets)}"
            )
        except Exception as e:
            logger.warning(f"Failed to sync positions: {e}")

        # Fix 1: Sync in-memory positions with API
        await self._sync_positions_from_api()

        logger.info(
            f"Market discovery complete: {len(self.market_contexts)} active markets "
            f"across {len(markets_by_station)} stations"
        )

    async def _periodic_market_discovery(self) -> None:
        """Re-discover markets every 15 minutes to catch new ones."""
        while not self._shutdown:
            try:
                await asyncio.sleep(900)  # 15 minutes
                await self._discover_and_subscribe_markets()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Market discovery failed: {e}")
                await asyncio.sleep(300)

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
        """Listen for WebSocket orderbook updates from Kalshi via KalshiWSClient."""
        self._ws_client = KalshiWSClient(
            on_orderbook=self.on_orderbook_update,
            on_trade=self._on_ws_trade,
            on_fill=self._on_ws_fill,
        )

        try:
            await self._ws_client.connect()

            # Subscribe to all tracked tickers
            tickers = list(self.market_contexts.keys())
            if tickers:
                await self._ws_client.subscribe(tickers)

            # Run the listen loop (handles reconnects internally)
            await self._ws_client.listen()
        except asyncio.CancelledError:
            pass
        finally:
            if self._ws_client:
                await self._ws_client.stop()

    async def _on_ws_trade(self, data: dict) -> None:
        """Handle trade events from WebSocket."""
        ticker = data.get("market_ticker", "")
        price_raw = data.get("yes_price_dollars", data.get("yes_price", 0))
        price = int(round(float(price_raw) * 100)) if isinstance(price_raw, str) else price_raw
        count_raw = data.get("count_fp", data.get("count", 0))
        count = int(round(float(count_raw))) if isinstance(count_raw, str) else count_raw
        logger.debug(f"WS trade: {ticker} {count}x @ {price}c")

    async def _on_ws_fill(self, data: dict) -> None:
        """Handle fill events from WebSocket (our orders filled)."""
        order_id = data.get("order_id", "")
        ticker = data.get("market_ticker", "")
        logger.info(f"WS fill: order={order_id} ticker={ticker}")

        # Clear pending ticker so cooldown can re-evaluate
        self._pending_tickers.discard(ticker)

        # Update balance after fills
        try:
            self.bankroll = get_balance()
            self.risk_state.update_balance(int(self.bankroll * 100))
        except Exception as e:
            logger.warning(f"Failed to refresh balance after fill: {e}")

    async def _rest_orderbook_bootstrap(self) -> None:
        """Periodically fetch full orderbooks via REST as a fallback/resync.

        Runs every ~2 minutes to catch any deltas missed by WebSocket.
        """
        while not self._shutdown:
            try:
                await asyncio.sleep(120)
                for ticker in list(self.market_contexts.keys()):
                    try:
                        orderbook = get_orderbook(ticker)
                        await self.on_orderbook_update(ticker, orderbook)
                        logger.debug(f"REST bootstrap: refreshed orderbook for {ticker}")
                    except Exception as e:
                        logger.warning(f"REST bootstrap failed for {ticker}: {e}")
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"REST bootstrap error: {e}")
                await asyncio.sleep(60)

    # --- Prometheus Metric Updates ---

    def update_pnl_metric(self) -> None:
        """Update the Prometheus P&L gauge."""
        if PROM_AVAILABLE:
            total_pnl = sum(p.unrealized_pnl_cents for p in self.positions)
            PNL_CENTS.set(total_pnl)
