"""Risk Engine tests.

Tests the rule layer, prediction horizons, NPH handling, and the demo scenario.
Run: cd backend && pytest app/tests/test_risk_engine.py -v
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.schemas.activity import ActivityIntensity, ActivityLog, ActivityType
from app.schemas.glucose import GlucoseReading, GlucoseTrend
from app.schemas.insulin import InsulinLog, InsulinType
from app.schemas.meal import MealLogEntry
from app.schemas.risk import RiskAssessRequest, RiskLevel
from app.services.risk_engine.engine import RiskEngine


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _glucose(value: float, rate: float | None = None, trend: GlucoseTrend | None = None) -> GlucoseReading:
    return GlucoseReading(
        value_mg_dl=value,
        timestamp=_now(),
        rate_of_change=rate,
        trend=trend,
    )


def _insulin(
    minutes_ago: float,
    insulin_type: InsulinType = InsulinType.REGULAR,
    dose: float = 4.0,
) -> InsulinLog:
    return InsulinLog(
        insulin_type=insulin_type,
        dose_units=dose,
        timestamp=_now() - timedelta(minutes=minutes_ago),
    )


def _meal(minutes_ago: float, carbs_g: float = 60.0) -> MealLogEntry:
    return MealLogEntry(
        meal_text="Test meal",
        total_carbs_g=carbs_g,
        timestamp=_now() - timedelta(minutes=minutes_ago),
    )


def _activity(minutes_ago: float, duration: float = 20.0, intensity: ActivityIntensity = ActivityIntensity.MODERATE) -> ActivityLog:
    return ActivityLog(
        activity_type=ActivityType.WALKING,
        duration_minutes=duration,
        intensity=intensity,
        timestamp=_now() - timedelta(minutes=minutes_ago),
    )


class TestCriticalGlucose:
    def test_glucose_below_70_forces_high(self, risk_engine: RiskEngine):
        """Any glucose < 70 must always produce HIGH regardless of other factors."""
        req = RiskAssessRequest(glucose=_glucose(65.0))
        result = risk_engine.assess(req)
        assert result.risk_level == RiskLevel.HIGH

    def test_glucose_at_69_forces_high(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(glucose=_glucose(69.0))
        result = risk_engine.assess(req)
        assert result.risk_level == RiskLevel.HIGH

    def test_glucose_at_55_forces_high(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(glucose=_glucose(55.0))
        result = risk_engine.assess(req)
        assert result.risk_level == RiskLevel.HIGH
        assert result.probability >= 0.75

    def test_reasons_mention_hypoglycemic(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(glucose=_glucose(65.0))
        result = risk_engine.assess(req)
        reasons_text = " ".join(result.reasons).lower()
        assert "hypoglycemic" in reasons_text or "low" in reasons_text


class TestRapidFall:
    def test_rapid_fall_forces_high(self, risk_engine: RiskEngine):
        """Rate < -2.0 mg/dL/min must force HIGH."""
        req = RiskAssessRequest(glucose=_glucose(95.0, rate=-2.5))
        result = risk_engine.assess(req)
        assert result.risk_level == RiskLevel.HIGH

    def test_rapid_fall_reasons_mention_rate(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(glucose=_glucose(95.0, rate=-2.5))
        result = risk_engine.assess(req)
        reasons_text = " ".join(result.reasons).lower()
        assert "rapidly" in reasons_text or "fall" in reasons_text


class TestSignificantFall:
    def test_falling_trend_below_90_produces_high(self, risk_engine: RiskEngine):
        """Falling at -1.8 with glucose 78 → HIGH (demo scenario)."""
        req = RiskAssessRequest(
            glucose=_glucose(78.0, rate=-1.8, trend=GlucoseTrend.FALLING),
            insulin_logs=[_insulin(45, InsulinType.REGULAR)],
            activity_logs=[_activity(30)],
        )
        result = risk_engine.assess(req)
        assert result.risk_level == RiskLevel.HIGH

    def test_moderate_fall_higher_glucose_not_forced_high(self, risk_engine: RiskEngine):
        """Falling at -1.2 with glucose 105 should not be forced HIGH."""
        req = RiskAssessRequest(glucose=_glucose(105.0, rate=-1.2))
        result = risk_engine.assess(req)
        # Should be LOW or MEDIUM, not HIGH (no forcing rule triggered)
        assert result.risk_level in (RiskLevel.LOW, RiskLevel.MEDIUM)


class TestStableGlucose:
    def test_stable_high_glucose_is_low_risk(self, risk_engine: RiskEngine):
        """Stable glucose at 120 mg/dL with no other risk factors → LOW."""
        req = RiskAssessRequest(glucose=_glucose(120.0, rate=0.2))
        result = risk_engine.assess(req)
        assert result.risk_level == RiskLevel.LOW

    def test_rising_glucose_is_low_risk(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(glucose=_glucose(130.0, rate=1.5))
        result = risk_engine.assess(req)
        assert result.risk_level == RiskLevel.LOW


class TestInsulinTiming:
    def test_regular_insulin_at_peak_elevates_risk(self, risk_engine: RiskEngine):
        """Regular insulin at its peak window (~150 min) with low-normal glucose → elevated risk."""
        req = RiskAssessRequest(
            glucose=_glucose(85.0),
            insulin_logs=[_insulin(150, InsulinType.REGULAR)],
        )
        result = risk_engine.assess(req)
        assert result.risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH)

    def test_insulin_past_duration_does_not_elevate(self, risk_engine: RiskEngine):
        """Regular insulin taken 8+ hours ago (past duration) should not add to risk."""
        req = RiskAssessRequest(
            glucose=_glucose(100.0),
            insulin_logs=[_insulin(500, InsulinType.REGULAR)],  # ~8.3h ago, well past 6h duration
        )
        result = risk_engine.assess(req)
        # Insulin is past duration; should be LOW with stable glucose
        assert result.risk_level == RiskLevel.LOW

    def test_nph_in_active_window_adds_risk(self, risk_engine: RiskEngine):
        """NPH at 4h (within 90min–12h active window) + borderline glucose → elevated."""
        req = RiskAssessRequest(
            glucose=_glucose(88.0),
            insulin_logs=[_insulin(240, InsulinType.NPH)],  # 4h ago, within NPH window
        )
        result = risk_engine.assess(req)
        assert result.risk_level in (RiskLevel.MEDIUM, RiskLevel.HIGH)

    def test_nph_reasons_mention_prolonged_window(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(
            glucose=_glucose(88.0),
            insulin_logs=[_insulin(240, InsulinType.NPH)],
        )
        result = risk_engine.assess(req)
        reasons_text = " ".join(result.reasons).lower()
        # Should mention NPH or prolonged window
        assert "nph" in reasons_text or "prolonged" in reasons_text or "hours" in reasons_text

    def test_rapid_acting_horizon_30_min(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(
            glucose=_glucose(78.0),
            insulin_logs=[_insulin(30, InsulinType.RAPID_ACTING)],
        )
        result = risk_engine.assess(req)
        assert result.prediction_horizon_minutes == 30

    def test_regular_insulin_horizon_60_min(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(
            glucose=_glucose(78.0),
            insulin_logs=[_insulin(45, InsulinType.REGULAR)],
        )
        result = risk_engine.assess(req)
        assert result.prediction_horizon_minutes == 60

    def test_nph_horizon_90_min(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(
            glucose=_glucose(85.0),
            insulin_logs=[_insulin(180, InsulinType.NPH)],
        )
        result = risk_engine.assess(req)
        assert result.prediction_horizon_minutes == 90


class TestActivityEffect:
    def test_recent_activity_adds_reasons(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(
            glucose=_glucose(85.0),
            insulin_logs=[_insulin(60, InsulinType.REGULAR)],
            activity_logs=[_activity(30, duration=30, intensity=ActivityIntensity.HIGH)],
        )
        result = risk_engine.assess(req)
        reasons_text = " ".join(result.reasons).lower()
        assert "activity" in reasons_text or "exercise" in reasons_text or "walk" in reasons_text


class TestDemoScenario:
    def test_demo_scenario_produces_high_risk(self, risk_engine: RiskEngine):
        """The exact demo scenario must reliably produce HIGH risk."""
        req = RiskAssessRequest(
            glucose=_glucose(78.0, rate=-1.8, trend=GlucoseTrend.FALLING),
            insulin_logs=[_insulin(45, InsulinType.REGULAR, dose=4.0)],
            meal_logs=[_meal(60, carbs_g=66.0)],
            activity_logs=[_activity(30, duration=20)],
        )
        result = risk_engine.assess(req)
        assert result.risk_level == RiskLevel.HIGH
        assert result.probability >= 0.75
        assert len(result.reasons) >= 1

    def test_demo_scenario_has_disclaimer(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(
            glucose=_glucose(78.0, rate=-1.8, trend=GlucoseTrend.FALLING),
            insulin_logs=[_insulin(45, InsulinType.REGULAR)],
        )
        result = risk_engine.assess(req)
        assert result.disclaimer
        assert "decision support" in result.disclaimer.lower()

    def test_demo_probability_between_0_and_1(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(glucose=_glucose(78.0, rate=-1.8))
        result = risk_engine.assess(req)
        assert 0.0 <= result.probability <= 1.0

    def test_demo_confidence_between_0_and_1(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(glucose=_glucose(78.0, rate=-1.8))
        result = risk_engine.assess(req)
        assert 0.0 <= result.confidence <= 1.0


class TestMissingOptionalFields:
    def test_no_insulin_no_crash(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(glucose=_glucose(82.0))
        result = risk_engine.assess(req)
        assert result is not None
        assert result.risk_level is not None

    def test_no_activity_no_crash(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(
            glucose=_glucose(85.0),
            insulin_logs=[_insulin(60)],
        )
        result = risk_engine.assess(req)
        assert result is not None

    def test_no_meal_no_crash(self, risk_engine: RiskEngine):
        req = RiskAssessRequest(
            glucose=_glucose(85.0),
            insulin_logs=[_insulin(60)],
            activity_logs=[_activity(45)],
        )
        result = risk_engine.assess(req)
        assert result is not None

    def test_glucose_only_produces_valid_response(self, risk_engine: RiskEngine):
        """Engine must return a valid response even with only glucose provided."""
        req = RiskAssessRequest(glucose=_glucose(100.0))
        result = risk_engine.assess(req)
        assert result.risk_level in (RiskLevel.LOW, RiskLevel.MEDIUM, RiskLevel.HIGH)
        assert result.reasons is not None
        assert result.model_version == "v0-rules-only"
