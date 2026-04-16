"""
Unit tests for the risk controls system.

Tests daily/weekly loss limits, consecutive loss tracking,
drawdown protection, and deployment caps.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.risk.state import RiskState, RiskStateData, TradeRecord
from src.risk.controls import (
    RiskControls,
    DAILY_LOSS_LIMIT_PCT,
    WEEKLY_LOSS_LIMIT_PCT,
    CONSECUTIVE_LOSS_PAUSE,
    CONSECUTIVE_LOSS_PAUSE_HOURS,
    DRAWDOWN_CAUTION_PCT,
    DRAWDOWN_REDUCE_PCT,
    DRAWDOWN_HALT_PCT,
    DAILY_DEPLOY_CAP_PCT,
    MAX_PER_CITY_PCT,
)


# Helper to create a fresh RiskState without disk persistence
def make_risk_state(
    balance_cents: int = 14100,
    peak_cents: int = 14100,
    daily_pnl: int = 0,
    weekly_pnl: int = 0,
    consecutive_losses: int = 0,
) -> RiskState:
    rs = RiskState(state_file=None)
    rs.data.current_balance_cents = balance_cents
    rs.data.peak_balance_cents = peak_cents
    rs.data.daily_pnl_cents = daily_pnl
    rs.data.weekly_pnl_cents = weekly_pnl
    rs.data.consecutive_losses = consecutive_losses
    rs.data.daily_date = datetime.now(timezone.utc).date().isoformat()
    return rs


class TestRiskControlsConstants:
    """Verify that risk control constants match the implementation plan."""

    def test_daily_loss_limit(self):
        assert DAILY_LOSS_LIMIT_PCT == 0.05

    def test_weekly_loss_limit(self):
        assert WEEKLY_LOSS_LIMIT_PCT == 0.12

    def test_consecutive_loss_pause(self):
        assert CONSECUTIVE_LOSS_PAUSE == 3

    def test_consecutive_loss_pause_hours(self):
        assert CONSECUTIVE_LOSS_PAUSE_HOURS == 24

    def test_drawdown_caution(self):
        assert DRAWDOWN_CAUTION_PCT == 0.20

    def test_drawdown_reduce(self):
        assert DRAWDOWN_REDUCE_PCT == 0.35

    def test_drawdown_halt(self):
        assert DRAWDOWN_HALT_PCT == 0.50

    def test_daily_deploy_cap(self):
        assert DAILY_DEPLOY_CAP_PCT == 0.70

    def test_max_per_city(self):
        assert MAX_PER_CITY_PCT == 0.35


class TestCanTradeDailyLoss:
    """Test daily loss limit enforcement."""

    def test_no_losses_can_trade(self):
        rs = make_risk_state(balance_cents=14100)
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade()
        assert allowed is True

    def test_within_daily_limit_can_trade(self):
        rs = make_risk_state(balance_cents=14100, daily_pnl=-500)
        rc = RiskControls(rs)
        # Daily limit = 5% of $141 = $7.05 = 705c. -500c < 705c
        allowed, reason = rc.can_trade()
        assert allowed is True

    def test_daily_limit_reached_blocked(self):
        rs = make_risk_state(balance_cents=14100, daily_pnl=-800)
        rc = RiskControls(rs)
        # Daily limit = max(500, 5% of 14100) = max(500, 705) = 705c
        # -800 < -705, so blocked
        allowed, reason = rc.can_trade()
        assert allowed is False
        assert "Daily loss limit" in reason

    def test_daily_limit_has_minimum_floor(self):
        """Even with tiny balance, daily limit should be at least 500c ($5)."""
        rs = make_risk_state(balance_cents=1000, daily_pnl=-600)
        rc = RiskControls(rs)
        # 5% of $10 = $0.50 = 50c, but floor is 500c
        # -600 < -500, so blocked
        allowed, reason = rc.can_trade()
        assert allowed is False


class TestCanTradeWeeklyLoss:
    """Test weekly loss limit enforcement."""

    def test_within_weekly_limit_can_trade(self):
        rs = make_risk_state(balance_cents=14100, weekly_pnl=-1000)
        rc = RiskControls(rs)
        # Weekly limit = 12% of $141 = $16.92 = 1692c
        allowed, reason = rc.can_trade()
        assert allowed is True

    def test_weekly_limit_reached_blocked(self):
        rs = make_risk_state(balance_cents=14100, weekly_pnl=-1800)
        rc = RiskControls(rs)
        # Weekly limit = max(1000, 12% of 14100) = max(1000, 1692) = 1692c
        # -1800 < -1692, so blocked
        allowed, reason = rc.can_trade()
        assert allowed is False
        assert "Weekly loss limit" in reason


class TestCanTradeConsecutiveLosses:
    """Test consecutive loss pause enforcement."""

    def test_two_losses_can_trade(self):
        rs = make_risk_state(consecutive_losses=2)
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade()
        assert allowed is True

    def test_three_losses_triggers_pause(self):
        rs = make_risk_state(consecutive_losses=3)
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade()
        assert allowed is False
        assert "consecutive losses" in reason.lower()

    def test_pause_expires(self):
        """After pause duration, trading should resume."""
        rs = make_risk_state(consecutive_losses=3)
        # Set pause to the past
        rs.data.paused_until = (
            datetime.now(timezone.utc) - timedelta(hours=1)
        ).isoformat()
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade()
        assert allowed is True

    def test_pause_not_expired(self):
        """During pause, trading blocked."""
        rs = make_risk_state(consecutive_losses=3)
        rs.data.paused_until = (
            datetime.now(timezone.utc) + timedelta(hours=12)
        ).isoformat()
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade()
        assert allowed is False


class TestCanTradeDrawdown:
    """Test drawdown protection levels."""

    def test_no_drawdown_can_trade(self):
        rs = make_risk_state(balance_cents=14100, peak_cents=14100)
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade(conviction_score=70)
        assert allowed is True

    def test_10pct_drawdown_can_trade(self):
        """10% drawdown — below 20% caution level, all trades allowed."""
        rs = make_risk_state(balance_cents=9000, peak_cents=10000)
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade(conviction_score=70)
        assert allowed is True

    def test_20pct_drawdown_high_conviction_passes(self):
        """20%+ drawdown — only high conviction (>= 85) trades allowed."""
        # Use 7900/10000 = 21% drawdown to avoid float boundary issues
        rs = make_risk_state(balance_cents=7900, peak_cents=10000)
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade(conviction_score=90)
        assert allowed is True

    def test_20pct_drawdown_low_conviction_blocked(self):
        """20%+ drawdown — low conviction blocked."""
        rs = make_risk_state(balance_cents=7900, peak_cents=10000)
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade(conviction_score=75)
        assert allowed is False
        assert "conviction" in reason.lower()

    def test_35pct_drawdown_still_allows_high_conviction(self):
        """35% drawdown — sizes halved but trading allowed for high conviction."""
        rs = make_risk_state(balance_cents=6500, peak_cents=10000)
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade(conviction_score=90)
        assert allowed is True

    def test_50pct_drawdown_halts_everything(self):
        """50% drawdown — all trading halted regardless of conviction."""
        rs = make_risk_state(balance_cents=5000, peak_cents=10000)
        rc = RiskControls(rs)
        allowed, reason = rc.can_trade(conviction_score=99)
        assert allowed is False
        assert "HALT" in reason


class TestSizeMultiplier:
    """Test the drawdown-based size multiplier."""

    def test_normal_conditions(self):
        rs = make_risk_state(balance_cents=14100, peak_cents=14100)
        rc = RiskControls(rs)
        assert rc.get_size_multiplier() == 1.0

    def test_35pct_drawdown_halves_size(self):
        rs = make_risk_state(balance_cents=6500, peak_cents=10000)
        rc = RiskControls(rs)
        assert rc.get_size_multiplier() == 0.5

    def test_50pct_drawdown_zero_size(self):
        rs = make_risk_state(balance_cents=5000, peak_cents=10000)
        rc = RiskControls(rs)
        assert rc.get_size_multiplier() == 0.0


class TestDeploymentLimits:
    """Test daily and per-city deployment caps."""

    def test_first_deployment_passes(self):
        rs = make_risk_state(balance_cents=14100)
        rc = RiskControls(rs)
        allowed, reason, adjusted = rc.check_deployment_limits(
            position_cents=500,
            city="CHI",
        )
        assert allowed is True
        assert adjusted == 500

    def test_daily_cap_limits_deployment(self):
        rs = make_risk_state(balance_cents=14100)
        rs.data.daily_deployed_cents = 9500  # Near 70% of $141 = $98.70 = 9870c
        rc = RiskControls(rs)
        allowed, reason, adjusted = rc.check_deployment_limits(
            position_cents=500,
            city="CHI",
        )
        assert allowed is True
        assert adjusted <= 9870 - 9500  # At most the remaining cap

    def test_daily_cap_exhausted(self):
        rs = make_risk_state(balance_cents=14100)
        rs.data.daily_deployed_cents = 10000  # Over 70% cap
        rc = RiskControls(rs)
        allowed, reason, adjusted = rc.check_deployment_limits(
            position_cents=500,
            city="CHI",
        )
        assert allowed is False

    def test_city_cap_limits_deployment(self):
        rs = make_risk_state(balance_cents=14100)
        # City cap = 35% of $141 = $49.35 = 4935c
        rs.data.city_deployed_cents["CHI"] = 4500
        rc = RiskControls(rs)
        allowed, reason, adjusted = rc.check_deployment_limits(
            position_cents=1000,
            city="CHI",
        )
        assert allowed is True
        assert adjusted <= 4935 - 4500

    def test_city_cap_exhausted(self):
        rs = make_risk_state(balance_cents=14100)
        rs.data.city_deployed_cents["CHI"] = 5000  # Over 35% cap
        rc = RiskControls(rs)
        allowed, reason, adjusted = rc.check_deployment_limits(
            position_cents=500,
            city="CHI",
        )
        assert allowed is False

    def test_different_city_unaffected(self):
        """CHI cap being full should not affect NY deployment."""
        rs = make_risk_state(balance_cents=14100)
        rs.data.city_deployed_cents["CHI"] = 5000
        rc = RiskControls(rs)
        allowed, reason, adjusted = rc.check_deployment_limits(
            position_cents=500,
            city="NY",
        )
        assert allowed is True
        assert adjusted == 500


class TestRiskStateTracking:
    """Test the RiskState trade tracking functionality."""

    def test_record_winning_trade(self):
        rs = make_risk_state(balance_cents=14100)
        rs.record_trade(TradeRecord(
            ticker="KXHIGHCHI-26APR16-B65",
            station="KMDW",
            city="CHI",
            side="YES",
            contracts=5,
            price_cents=50,
            pnl_cents=250,
            timestamp=datetime.now(timezone.utc).isoformat(),
            is_win=True,
        ))
        assert rs.data.daily_pnl_cents == 250
        assert rs.data.weekly_pnl_cents == 250
        assert rs.data.consecutive_losses == 0
        assert rs.data.wins_today == 1

    def test_record_losing_trade_increments_consecutive(self):
        rs = make_risk_state(balance_cents=14100)
        for i in range(3):
            rs.record_trade(TradeRecord(
                ticker=f"KXHIGHCHI-26APR16-B{65+i}",
                station="KMDW",
                city="CHI",
                side="YES",
                contracts=5,
                price_cents=50,
                pnl_cents=-250,
                timestamp=datetime.now(timezone.utc).isoformat(),
                is_win=False,
            ))
        assert rs.data.consecutive_losses == 3
        assert rs.data.losses_today == 3

    def test_win_resets_consecutive_losses(self):
        rs = make_risk_state(balance_cents=14100, consecutive_losses=2)
        rs.record_trade(TradeRecord(
            ticker="KXHIGHCHI-26APR16-B65",
            station="KMDW",
            city="CHI",
            side="YES",
            contracts=5,
            price_cents=50,
            pnl_cents=100,
            timestamp=datetime.now(timezone.utc).isoformat(),
            is_win=True,
        ))
        assert rs.data.consecutive_losses == 0

    def test_trade_history_capped_at_50(self):
        rs = make_risk_state(balance_cents=14100)
        for i in range(60):
            rs.record_trade(TradeRecord(
                ticker=f"TICKER-{i}",
                station="KMDW",
                city="CHI",
                side="YES",
                contracts=5,
                price_cents=50,
                pnl_cents=10,
                timestamp=datetime.now(timezone.utc).isoformat(),
                is_win=True,
            ))
        assert len(rs.data.trade_history) == 50

    def test_city_win_rate(self):
        rs = make_risk_state(balance_cents=14100)
        # 3 wins, 2 losses for CHI
        for pnl, is_win in [(100, True), (100, True), (-50, False), (100, True), (-50, False)]:
            rs.record_trade(TradeRecord(
                ticker="KXHIGHCHI-26APR16-B65",
                station="KMDW",
                city="CHI",
                side="YES",
                contracts=5,
                price_cents=50,
                pnl_cents=pnl,
                timestamp=datetime.now(timezone.utc).isoformat(),
                is_win=is_win,
            ))
        wr = rs.get_city_win_rate("CHI")
        assert abs(wr - 0.60) < 0.01  # 3/5 = 60%

    def test_city_win_rate_insufficient_data(self):
        rs = make_risk_state(balance_cents=14100)
        # Only 2 trades — not enough for reliable WR
        for _ in range(2):
            rs.record_trade(TradeRecord(
                ticker="KXHIGHCHI-26APR16-B65",
                station="KMDW",
                city="CHI",
                side="YES",
                contracts=5,
                price_cents=50,
                pnl_cents=100,
                timestamp=datetime.now(timezone.utc).isoformat(),
                is_win=True,
            ))
        wr = rs.get_city_win_rate("CHI")
        assert wr == 0.5  # Default neutral

    def test_drawdown_calculation(self):
        rs = make_risk_state(balance_cents=7050, peak_cents=14100)
        assert abs(rs.drawdown_pct - 0.50) < 0.01

    def test_no_drawdown(self):
        rs = make_risk_state(balance_cents=14100, peak_cents=14100)
        assert rs.drawdown_pct == 0.0

    def test_commit_deployment(self):
        rs = make_risk_state(balance_cents=14100)
        rs.commit_deployment(500, "CHI", "KXHIGHCHI-26APR16-B65")
        assert rs.data.daily_deployed_cents == 500
        assert rs.data.city_deployed_cents["CHI"] == 500
        assert rs.data.city_date_brackets["CHI:26APR16"] == 1


class TestRiskStatePersistence:
    """Test risk state disk persistence."""

    def test_save_and_load(self, tmp_path: Path):
        state_file = tmp_path / "risk_state.json"
        rs = RiskState(state_file=state_file)
        rs.data.peak_balance_cents = 91700
        rs.data.current_balance_cents = 14100
        rs.data.consecutive_losses = 2
        rs.data.daily_pnl_cents = -500
        rs.save()

        # Load into new instance
        rs2 = RiskState(state_file=state_file)
        assert rs2.data.peak_balance_cents == 91700
        assert rs2.data.current_balance_cents == 14100
        assert rs2.data.consecutive_losses == 2
        assert rs2.data.daily_pnl_cents == -500

    def test_no_file_creates_clean_state(self, tmp_path: Path):
        state_file = tmp_path / "nonexistent.json"
        rs = RiskState(state_file=state_file)
        assert rs.data.peak_balance_cents == 0
        assert rs.data.consecutive_losses == 0
