"""Risk Engine orchestrator.

Architecture:
    Input → Feature Extraction → Safety Rules → ML Layer (Logistic Regression) → Fusion Layer → Final Risk Tier

Safety Guarantee:
    Safety rules act as an immutable clinical floor. If critical safety conditions
    (severe hypoglycemia <70 mg/dL or rapid precipitous drop) are detected, the rule layer
    forces HIGH risk unconditionally, preventing any statistical model from overriding safety.
"""
from __future__ import annotations

import logging
import math
from pathlib import Path

from app.core.config import settings
from app.schemas.insulin import InsulinType
from app.schemas.risk import RiskAssessRequest, RiskAssessResponse, RiskLevel
from app.services.risk_engine.features import RiskFeatures, extract_features
from app.services.risk_engine.ml_model import HypoglycemiaRiskModel
from app.services.risk_engine.rules import RuleResult, evaluate_rules, score_to_level

logger = logging.getLogger(__name__)

# Fallback version identifier when no ML model artifact is loaded
_FALLBACK_MODEL_VERSION = "v0-rules-only"

# Prediction horizon in minutes, per insulin type
_PREDICTION_HORIZON: dict[InsulinType, int] = {
    InsulinType.RAPID_ACTING: 30,
    InsulinType.REGULAR: 60,
    InsulinType.NPH: 90,
    InsulinType.UNKNOWN: 60,
}

_SAFETY_DISCLAIMER = (
    "Carb Sync provides decision support only. This risk estimation is not a "
    "clinical diagnosis. Always follow your healthcare provider's guidance."
)


class RiskEngine:
    """Hybrid rule + ML hypoglycemia risk engine.

    Combines conservative clinical safety rules with a reproducible Logistic Regression
    risk model. If no ML model artifact is found, it degrades gracefully to the rule-based safety net.
    """

    def __init__(
        self,
        ml_model: HypoglycemiaRiskModel | None = None,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
    ) -> None:
        if ml_model is not None:
            self._ml_model: HypoglycemiaRiskModel | None = ml_model
        else:
            m_path = Path(model_path or settings.risk_model_path)
            meta_path = Path(metadata_path or settings.model_metadata_path)
            if m_path.exists():
                self._ml_model = HypoglycemiaRiskModel(m_path, meta_path)
            else:
                self._ml_model = None

    @property
    def ml_model(self) -> HypoglycemiaRiskModel | None:
        return self._ml_model

    def assess(self, request: RiskAssessRequest) -> RiskAssessResponse:
        """Run the complete risk pipeline and return a structured assessment."""

        # Step 1: Extract features
        features = extract_features(request)

        # Step 2: Rule-based layer (always runs — primary safety net)
        rule_result = evaluate_rules(features)

        # Step 3: ML layer
        ml_probability: float | None = self._run_ml(features)

        # Step 4: Fuse results into final risk tier
        return self._fuse(features, rule_result, ml_probability)

    # ── ML layer ───────────────────────────────────────────────────────────────

    def _run_ml(self, features: RiskFeatures) -> float | None:
        """Return ML probability or None if no model is loaded."""
        if self._ml_model is None or not self._ml_model.is_loaded:
            return None
        try:
            return self._ml_model.predict_proba(features)
        except Exception:
            logger.exception("ML model prediction failed — falling back to rules-only.")
            return None

    # ── Fusion ─────────────────────────────────────────────────────────────────

    def _fuse(
        self,
        features: RiskFeatures,
        rule_result: RuleResult,
        ml_probability: float | None,
    ) -> RiskAssessResponse:
        """Combine rule score and ML probability into a final risk assessment."""

        # Safety override: if any rule forces HIGH, we honour it unconditionally
        forced_level = rule_result.force_level

        # Compute a probability score
        if ml_probability is not None:
            # Weighted fusion: rules 40%, ML 60%
            rule_prob = self._score_to_probability(rule_result.total_score)
            probability = 0.4 * rule_prob + 0.6 * ml_probability
        else:
            # Rules-only: normalise score to [0, 1]
            probability = self._score_to_probability(rule_result.total_score)

        # Determine final risk level
        if forced_level == RiskLevel.HIGH:
            final_level = RiskLevel.HIGH
            probability = max(probability, 0.78)  # floor for forced-HIGH states
        elif ml_probability is not None:
            final_level = self._probability_to_level(probability)
        else:
            final_level = score_to_level(rule_result.total_score)

        # Confidence based on data completeness
        max_confidence = 0.82 if ml_probability is None else 0.95
        confidence = round(features.data_completeness * max_confidence, 2)

        # Prediction horizon based on insulin type
        horizon = _PREDICTION_HORIZON.get(
            features.insulin.insulin_type if features.insulin.found else InsulinType.UNKNOWN,
            60,
        )

        # Build reasons list (rules first, then ML feature contributions)
        reasons = list(rule_result.reasons)
        if self._ml_model is not None and self._ml_model.is_loaded:
            ml_explanations = self._ml_model.explain(features, max_features=2)
            for exp in ml_explanations:
                if exp not in reasons:
                    reasons.append(exp)

        reasons = reasons[:5]
        if not reasons:
            reasons = [self._default_reason(final_level, features)]

        version = (
            self._ml_model.version
            if (self._ml_model and self._ml_model.is_loaded)
            else _FALLBACK_MODEL_VERSION
        )

        logger.info(
            "Risk assessed: level=%s prob=%.2f ml_prob=%s conf=%.2f score=%d version=%s",
            final_level.value,
            probability,
            f"{ml_probability:.2f}" if ml_probability is not None else "None",
            confidence,
            rule_result.total_score,
            version,
        )

        return RiskAssessResponse(
            risk_level=final_level,
            prediction_horizon_minutes=horizon,
            probability=round(probability, 3),
            ml_probability=round(ml_probability, 3) if ml_probability is not None else None,
            confidence=confidence,
            reasons=reasons,
            model_version=version,
            disclaimer=_SAFETY_DISCLAIMER,
        )

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _score_to_probability(score: int) -> float:
        """Map a rule score to a probability-like value via a sigmoid curve."""
        return round(1 / (1 + math.exp(-0.5 * (score - 5))), 3)

    @staticmethod
    def _probability_to_level(probability: float) -> RiskLevel:
        if probability >= 0.65:
            return RiskLevel.HIGH
        if probability >= 0.35:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW

    @staticmethod
    def _default_reason(level: RiskLevel, features: RiskFeatures) -> str:
        if level == RiskLevel.HIGH:
            return (
                f"Multiple risk factors detected at glucose {features.current_glucose:.0f} mg/dL."
            )
        if level == RiskLevel.MEDIUM:
            return (
                f"Glucose ({features.current_glucose:.0f} mg/dL) and current context "
                "suggest monitoring is advisable."
            )
        return f"Glucose ({features.current_glucose:.0f} mg/dL) is stable. Continue regular monitoring."
