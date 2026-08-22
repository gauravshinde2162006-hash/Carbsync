"""Recommendation Engine.

Produces safe, explainable, advisory-only recommendations. This engine:

  - NEVER recommends an insulin dose
  - NEVER claims clinical certainty
  - References the 15-15 rule only as general educational context,
    attributed to its origin, not as a personalised prescription
  - Always includes a safety disclaimer
  - Always explains its reasoning (traceability for judges + users)
"""
from __future__ import annotations

from app.schemas.carb import CarbDecomposeResponse
from app.schemas.recommendation import RecommendationRequest, RecommendationResponse
from app.schemas.risk import RiskLevel

_DISCLAIMER = (
    "Carb Sync provides decision support only. This output is not medical advice "
    "and must not replace guidance from your healthcare provider or diabetes care team."
)

_FIFTEEN_FIFTEEN_REF = "15-15 Rule (general diabetes education guideline)"


class RecommendationEngine:
    """Fuses risk assessment and carb context into a safety-oriented recommendation."""

    def generate(self, request: RecommendationRequest) -> RecommendationResponse:
        risk = request.risk_assessment
        carb = request.carb_result

        if risk.risk_level == RiskLevel.HIGH:
            return self._high_risk_recommendation(risk.reasons, carb)
        if risk.risk_level == RiskLevel.MEDIUM:
            return self._medium_risk_recommendation(risk.reasons, risk.prediction_horizon_minutes, carb)
        return self._low_risk_recommendation(risk.reasons)

    # ── HIGH risk ──────────────────────────────────────────────────────────────

    def _high_risk_recommendation(
        self,
        reasons: list[str],
        carb: CarbDecomposeResponse | None,
    ) -> RecommendationResponse:
        reason_text = self._format_reasons(reasons)

        has_recent_meal = (
            carb is not None
            and carb.status in ("success", "partial")
            and carb.total_carbs_g is not None
            and carb.total_carbs_g >= 15.0
        )

        if has_recent_meal:
            primary = (
                "Elevated low-glucose risk detected. You recently consumed a meal — "
                "monitor closely as carbohydrate absorption is ongoing. "
                "Follow your clinician-provided hypoglycemia management plan if symptoms appear."
            )
            monitoring = (
                "Recheck blood glucose in 15 minutes. If glucose continues to fall "
                "or symptoms develop, follow your clinician's hypoglycemia protocol."
            )
            suggested_carbs: float | None = None
            ref: str | None = None
        else:
            primary = (
                "Elevated low-glucose risk detected. Follow your clinician-provided "
                "hypoglycemia management plan. If you feel symptoms, act promptly."
            )
            monitoring = (
                "Recheck blood glucose in 15 minutes. If glucose remains low, "
                "repeat as directed by your clinician."
            )
            # Reference 15g as educational context only — not a personalised prescription
            suggested_carbs = 15.0
            ref = _FIFTEEN_FIFTEEN_REF

        return RecommendationResponse(
            risk_level=RiskLevel.HIGH,
            primary_action=primary,
            reason=reason_text,
            monitoring_instruction=monitoring,
            suggested_carbs_advisory_g=suggested_carbs,
            reference_guideline=ref,
            disclaimer=_DISCLAIMER,
        )

    # ── MEDIUM risk ────────────────────────────────────────────────────────────

    def _medium_risk_recommendation(
        self,
        reasons: list[str],
        horizon_minutes: int,
        carb: CarbDecomposeResponse | None,
    ) -> RecommendationResponse:
        reason_text = self._format_reasons(reasons)
        return RecommendationResponse(
            risk_level=RiskLevel.MEDIUM,
            primary_action=(
                f"Glucose trend suggests possible low-glucose risk in the next "
                f"{horizon_minutes} minutes. Monitor closely and ensure fast-acting "
                "carbohydrate is accessible."
            ),
            reason=reason_text,
            monitoring_instruction=(
                "Check blood glucose within 30 minutes, or sooner if you notice symptoms "
                "such as shakiness, sweating, or dizziness."
            ),
            suggested_carbs_advisory_g=None,
            reference_guideline=None,
            disclaimer=_DISCLAIMER,
        )

    # ── LOW risk ───────────────────────────────────────────────────────────────

    def _low_risk_recommendation(self, reasons: list[str]) -> RecommendationResponse:
        reason_text = self._format_reasons(reasons) if reasons else (
            "Current glucose and trend do not indicate immediate risk."
        )
        return RecommendationResponse(
            risk_level=RiskLevel.LOW,
            primary_action=(
                "No immediate action required. Continue your regular glucose monitoring schedule."
            ),
            reason=reason_text,
            monitoring_instruction=(
                "Continue monitoring at your usual intervals. Stay aware of any changes in "
                "how you feel, especially after meals, exercise, or insulin doses."
            ),
            suggested_carbs_advisory_g=None,
            reference_guideline=None,
            disclaimer=_DISCLAIMER,
        )

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _format_reasons(reasons: list[str]) -> str:
        if not reasons:
            return "Risk factors assessed from current glucose, insulin, meal, and activity data."
        if len(reasons) == 1:
            return reasons[0]
        items = "; ".join(reasons)
        return f"Contributing factors: {items}."
