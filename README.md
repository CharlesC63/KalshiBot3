# KalshiBot 3.0

Production-grade weather prediction trading system for Kalshi binary markets.

## System Architecture

KalshiBot 3.0 ingests a 164-member grand ensemble (GFS 31 + AI-GFS 31 + ECMWF IFS 51 + AIFS ENS 51), applies station-level EMOS probabilistic calibration, runs a live alpha mining and decay engine, sizes bets via fractional Kelly with tail-risk controls, and executes orders through the Kalshi REST/WebSocket API.

### Information Flow

```
Raw NWP Ensembles ──► EMOS Calibrator ──► Calibrated P(event) ──► Edge Calculator
                                                                        │
METAR Observations ──► Settlement Intelligence ──► Expected Settlement ──┤
                                                                        │
Kalshi Orderbook ──────────────────────────► Market Mid Price ───────────┤
                                                                        ▼
Alpha Registry ──────────────────────────────────────────────► Kelly Sizer
                                                                   │
Alpha Decay Monitor ───────────────────────────────────────────────┤
                                                                   ▼
                                                            Order Executor
```

### Three Questions Every 5 Minutes

1. **What do the calibrated models say the true probability is?** (EMOS + ensemble)
2. **What does the market price imply the probability is?** (Kalshi orderbook)
3. **Is the gap (edge) large enough to bet after costs and decay?** (Alpha + Kelly)

## Project Structure

```
├── config/
│   ├── settings.py          # Pydantic BaseSettings: all env vars typed
│   ├── stations.yaml        # ICAO codes, lat/lon, NWS office IDs, ticker mappings
│   └── markets.yaml         # Active Kalshi market definitions with settlement rules
├── src/
│   ├── ingestion/           # Data fetchers
│   │   ├── ensemble.py      # Open-Meteo Pro API client (164 ensemble members)
│   │   ├── metar.py         # METAR/SPECI observation poller
│   │   ├── nws.py           # NWS API client (forecasts + CLI reports)
│   │   └── kalshi.py        # Kalshi REST + WebSocket client
│   ├── calibration/
│   │   └── emos.py          # EMOS engine (fit/predict/score/online update)
│   ├── alpha/
│   │   ├── registry.py      # Alpha signal registry and combiner
│   │   ├── miner.py         # Nightly alpha discovery via walk-forward validation
│   │   └── decay.py         # IC-based signal decay monitor
│   ├── sizing/
│   │   └── kelly.py         # Fractional Kelly criterion with risk controls
│   ├── execution/
│   │   └── executor.py      # Order management
│   ├── settlement/
│   │   └── intelligence.py  # ASOS rounding + DST + NWS bias corrections
│   └── orchestrator.py      # Main coordination loop
├── tests/
│   ├── conftest.py          # Shared fixtures
│   ├── test_kelly.py        # Kelly criterion math tests
│   └── test_emos.py         # EMOS calibration tests
├── scripts/
│   ├── backfill_emos.py     # One-time historical EMOS training
│   └── run_bot.py           # Entry point
└── data/
    ├── emos_params/         # Persisted EMOS coefficients (gitignored)
    └── alpha_store/         # Alpha registry state (gitignored)
```

## Key Concepts

### Why 164 Ensemble Members?
More members = better probability distribution tails. Kalshi markets often misprice 5-15% probability events. The grand ensemble combines GFS (31), AI-GFS (31), ECMWF IFS (51), and AIFS ENS (51).

### Why EMOS?
Raw NWP ensembles are **underdispersed** (overconfident). EMOS fits a Gaussian predictive distribution that corrects both mean bias and spread, making probability estimates trustworthy.

### Why Alpha Decay Monitoring?
Alpha decays because markets learn. When a signal generates consistent profits, other traders notice. The decay monitor tracks IC (Information Coefficient) and reduces weights before losses accumulate.

### Why Fractional Kelly?
Full Kelly is theoretically optimal but too aggressive in practice. Quarter-Kelly reduces expected growth rate slightly but dramatically reduces drawdown variance.

## Quick Start

```bash
# 1. Copy environment template
cp .env.example .env
# Fill in API keys

# 2. Install dependencies
pip install -e ".[dev]"

# 3. Train initial EMOS parameters
python scripts/backfill_emos.py

# 4. Run in dry-run mode
python scripts/run_bot.py --dry-run
```

## Configuration

All settings are managed via environment variables (see `.env.example`). Key settings:

| Variable | Default | Description |
|----------|---------|-------------|
| `DRY_RUN` | `True` | Paper trading mode. **Never** set to False until fully tested. |
| `KELLY_FRACTION` | `0.25` | Quarter-Kelly bet sizing |
| `MAX_PORTFOLIO_RISK_PCT` | `0.02` | Max 2% of bankroll per trade |
| `MIN_EDGE_PCT` | `0.03` | Minimum 3 cent edge to place a bet |
| `EMOS_TRAINING_WINDOW_DAYS` | `30` | Rolling window for EMOS parameter fitting |

## Requirements

- Python 3.11+
- Linux (tested on Ubuntu 22.04) or macOS
- Kalshi API access
- Open-Meteo Pro API key (for ensemble data)
