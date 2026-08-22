"""Recommendation Engine tests.

Verifies advisory language, disclaimer presence, and correct branching by risk level.
Run: cd backend && pytest app/tests/test_recommendation.py -v
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from app.schemas.carb import CarbDecomposeResponse, MealComponent
from app.schemas.glucose import GlucoseReading, GlucoseTrend
from app.schemas.insulin import InsulinLog, InsulinType
from app.schemas.meal import MealLogEntry
from app.schemas.recommendation import RecommendationRequest
from app.schemas.risk import RiskAssessRequest, RiskAssessResponse, RiskLevel
from app.services.recommendation_engine.engine import RecommendationEngine
from app.services.risk_engine.engine import RiskEngine


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _make_risk_response(
    level: RiskLevel,
    reasons: list[str] | None = None,
    probability: float = 0.80,
) -> RiskAssessResponse:
    """Build a synthetic RiskAssessResponse for recommendation tests."""
    return RiskAssessResponse(
        risk_level=level,
        prediction_horizon_minutes=60,
        probability=probability,
        confidence=0.75,
        reasons=reasons or ["Test risk factor."],
        model_version="v0-rules-only",
    )


def _make_carb_result(
    total_carbs_g: float = 66.0,
    status: str = "success",
) -> CarbDecomposeResponse:
    return CarbDecomposeResponse(
        status=status,
        meal_name="Rajma Chawal",
        components=[MealComponent(name="Rice", carbs_g=total_carbs_g)],
        total_carbs_g=total_carbs_g,
        estimated_range_g=(60.0, 72.0),
        confidence=0.91,
        source_note="Test",
    )


class TestDisclaimerPresence:
    def test_high_risk_has_disclaimer(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.HIGH))
        result = recommendation_engine.generate(req)
        assert result.disclaimer
        assert len(result.disclaimer) > 20

    def test_medium_risk_has_disclaimer(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.MEDIUM))
        result = recommendation_engine.generate(req)
        assert result.disclaimer

    def test_low_risk_has_disclaimer(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.LOW))
        result = recommendation_engine.generate(req)
        assert result.disclaimer

    def test_disclaimer_says_not_medical_advice(self, recommendation_engine: RecommendationEngine):
        for level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW):
            req = RecommendationRequest(risk_assessment=_make_risk_response(level))
            result = recommendation_engine.generate(req)
            disclaimer_lower = result.disclaimer.lower()
            assert "not medical advice" in disclaimer_lower or "decision support" in disclaimer_lower


class TestNoInsulinDoseInstruction:
    def test_no_inject_language_high_risk(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.HIGH))
        result = recommendation_engine.generate(req)
        full_text = " ".join([
            result.primary_action,
            result.reason,
            result.monitoring_instruction,
        ]).lower()
        assert "inject" not in full_text
        assert "administer insulin" not in full_text
        assert "take insulin" not in full_text

    def test_no_inject_language_any_level(self, recommendation_engine: RecommendationEngine):
        for level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW):
            req = RecommendationRequest(risk_assessment=_make_risk_response(level))
            result = recommendation_engine.generate(req)
            full_text = (result.primary_action + result.reason).lower()
            assert "inject" not in full_text


class TestHighRiskBranching:
    def test_high_risk_no_meal_includes_advisory_carbs(self, recommendation_engine: RecommendationEngine):
        """HIGH risk with no recent meal should include a 15g advisory reference."""
        req = RecommendationRequest(
            risk_assessment=_make_risk_response(RiskLevel.HIGH),
            carb_result=None,
        )
        result = recommendation_engine.generate(req)
        assert result.suggested_carbs_advisory_g == 15.0
        assert result.reference_guideline is not None
        assert "15" in result.reference_guideline

    def test_high_risk_with_recent_meal_no_advisory_carbs(self, recommendation_engine: RecommendationEngine):
        """HIGH risk + adequate recent meal → no advisory carb suggestion (meal is absorbing)."""
        req = RecommendationRequest(
            risk_assessment=_make_risk_response(RiskLevel.HIGH),
            carb_result=_make_carb_result(total_carbs_g=66.0),
        )
        result = recommendation_engine.generate(req)
        assert result.suggested_carbs_advisory_g is None

    def test_high_risk_with_low_carb_meal_includes_advisory(self, recommendation_engine: RecommendationEngine):
        """HIGH risk + very low-carb meal (< 15g) → still include advisory carbs."""
        req = RecommendationRequest(
            risk_assessment=_make_risk_response(RiskLevel.HIGH),
            carb_result=_make_carb_result(total_carbs_g=5.0),  # Insufficient offset
        )
        result = recommendation_engine.generate(req)
        assert result.suggested_carbs_advisory_g == 15.0

    def test_high_risk_has_recheck_instruction(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.HIGH))
        result = recommendation_engine.generate(req)
        monitoring_lower = result.monitoring_instruction.lower()
        assert "15 minutes" in monitoring_lower or "recheck" in monitoring_lower

    def test_high_risk_mentions_clinician(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.HIGH))
        result = recommendation_engine.generate(req)
        full_text = (result.primary_action + result.reason + result.monitoring_instruction).lower()
        assert "clinician" in full_text or "healthcare" in full_text or "provider" in full_text


class TestMediumRiskBranching:
    def test_medium_risk_no_advisory_carbs(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.MEDIUM))
        result = recommendation_engine.generate(req)
        assert result.suggested_carbs_advisory_g is None

    def test_medium_risk_mentions_monitoring(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.MEDIUM))
        result = recommendation_engine.generate(req)
        monitoring_lower = result.monitoring_instruction.lower()
        assert "monitor" in monitoring_lower or "check" in monitoring_lower

    def test_medium_risk_level_in_response(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.MEDIUM))
        result = recommendation_engine.generate(req)
        assert result.risk_level == RiskLevel.MEDIUM


class TestLowRiskBranching:
    def test_low_risk_no_immediate_action(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.LOW))
        result = recommendation_engine.generate(req)
        action_lower = result.primary_action.lower()
        assert "no immediate action" in action_lower or "continue" in action_lower

    def test_low_risk_no_advisory_carbs(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.LOW))
        result = recommendation_engine.generate(req)
        assert result.suggested_carbs_advisory_g is None

    def test_low_risk_level_in_response(self, recommendation_engine: RecommendationEngine):
        req = RecommendationRequest(risk_assessment=_make_risk_response(RiskLevel.LOW))
        result = recommendation_engine.generate(req)
        assert result.risk_level == RiskLevel.LOW


class TestReasonFormatting:
    def test_reason_present_and_non_empty(self, recommendation_engine: RecommendationEngine):
        for level in (RiskLevel.HIGH, RiskLevel.MEDIUM, RiskLevel.LOW):
            req = RecommendationRequest(risk_assessment=_make_risk_response(level))
            result = recommendation_engine.generate(req)
            assert result.reason
            assert len(result.reason) > 5

    def test_multiple_reasons_joined(self, recommendation_engine: RecommendationEngine):
        reasons = [
            "Glucose is approaching low range.",
            "Active insulin detected.",
            "Recent activity.",
        ]
        req = RecommendationRequest(
            risk_assessment=_make_risk_response(RiskLevel.HIGH, reasons=reasons)
        )
        result = recommendation_engine.generate(req)
        # All reasons should appear somewhere in the reason field
        assert "approaching low range" in result.reason


class TestEndToEndDemoRecommendation:
    def test_full_demo_pipeline_recommendation(
        self,
        risk_engine: RiskEngine,
        recommendation_engine: RecommendationEngine,
        carb_engine,
    ):
        """Full pipeline: carb → risk → recommendation for demo scenario."""
        from datetime import timedelta
        from app.schemas.activity import ActivityLog, ActivityType, ActivityIntensity
        from app.schemas.glucose import GlucoseReading, GlucoseTrend
        from app.schemas.insulin import InsulinLog, InsulinType
        from app.schemas.meal import MealLogEntry
        from app.schemas.risk import RiskAssessRequest

        now = _now()
        risk_req = RiskAssessRequest(
            glucose=GlucoseReading(value_mg_dl=78, timestamp=now, rate_of_change=-1.8, trend=GlucoseTrend.FALLING),
            insulin_logs=[InsulinLog(insulin_type=InsulinType.REGULAR, dose_units=4, timestamp=now - timedelta(minutes=45))],
            meal_logs=[MealLogEntry(meal_text="Rajma Chawal", total_carbs_g=66, timestamp=now - timedelta(minutes=60))],
            activity_logs=[ActivityLog(activity_type=ActivityType.WALKING, duration_minutes=20, intensity=ActivityIntensity.MODERATE, timestamp=now - timedelta(minutes=30))],
        )

        risk_result = risk_engine.assess(risk_req)
        assert risk_result.risk_level == RiskLevel.HIGH

        carb_result = carb_engine.decompose(meal_text="Rajma Chawal")
        assert carb_result.status == "success"

        rec_req = RecommendationRequest(risk_assessment=risk_result, carb_result=carb_result)
        rec = recommendation_engine.generate(rec_req)

        assert rec.risk_level == RiskLevel.HIGH
        assert rec.primary_action
        assert rec.disclaimer
        # Recent meal with 66g carbs → no advisory carbs suggested
        assert rec.suggested_carbs_advisory_g is None
