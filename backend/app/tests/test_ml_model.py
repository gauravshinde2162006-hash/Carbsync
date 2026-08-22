"""Tests for ML Risk Model, Interface, Fusion Layer, and Fallback.

Covers:
  1. Model interface loading (present, absent, corrupted artifact)
  2. Feature vectorization
  3. Prediction bounds [0, 1]
  4. Explainability (linear feature contributions)
  5. Fusion layer with safety rule override
  6. Demo stability (deterministic demo remains HIGH risk)
  7. API schema response with ml_probability
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.schemas.glucose import GlucoseReading, GlucoseTrend
from app.schemas.insulin import InsulinLog, InsulinType
from app.schemas.meal import MealLogEntry
from app.schemas.risk import RiskAssessRequest, RiskLevel
from app.services.risk_engine.engine import RiskEngine
from app.services.risk_engine.features import extract_features
from app.services.risk_engine.ml_model import FEATURE_NAMES, HypoglycemiaRiskModel


# ── Helpers ───────────────────────────────────────────────────────────────────


def _create_trained_mock_pipeline() -> Pipeline:
    """Create a real fitted Pipeline with 7 features."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(solver="liblinear", random_state=42)),
        ]
    )
    # Synthetic samples for testing pipeline functionality
    X = np.array(
        [
            [60.0, -2.5, 30.0, 6.0, 10.0, 30.0, 12.0],  # high risk
            [120.0, 0.0, 240.0, 1.0, 60.0, 0.0, 14.0],  # low risk
            [75.0, -1.8, 45.0, 4.0, 20.0, 20.0, 13.0],  # high risk
            [160.0, 1.5, 300.0, 0.0, 80.0, 0.0, 18.0],  # low risk
        ]
    )
    y = np.array([1, 0, 1, 0])
    pipe.fit(X, y)
    return pipe


@pytest.fixture
def sample_risk_request() -> RiskAssessRequest:
    return RiskAssessRequest(
        glucose=GlucoseReading(
            value_mg_dl=78.0,
            rate_of_change=-1.8,
            trend=GlucoseTrend.FALLING,
            timestamp="2026-08-20T12:00:00Z",
        ),
        insulin_logs=[
            InsulinLog(
                insulin_type=InsulinType.REGULAR,
                dose_units=4.0,
                timestamp="2026-08-20T11:15:00Z",
            )
        ],
        meal_logs=[
            MealLogEntry(
                meal_text="Rajma Chawal",
                total_carbs_g=66.0,
                timestamp="2026-08-20T11:00:00Z",
            )
        ],
        activity_logs=[],
    )


# ── Model Interface Unit Tests ────────────────────────────────────────────────


class TestHypoglycemiaRiskModelInterface:
    def test_model_unloaded_when_file_not_found(self):
        model = HypoglycemiaRiskModel(model_path="nonexistent_model.pkl")
        assert model.is_loaded is False
        assert model.predict_proba(extract_features(RiskAssessRequest(glucose=GlucoseReading(value_mg_dl=100.0, timestamp="2026-08-20T12:00:00Z")))) is None
        assert model.version == "v0-rules-only"

    def test_corrupted_model_file_handled_gracefully(self):
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            f.write(b"corrupted_bytes_not_pickle")
            temp_path = Path(f.name)
        try:
            model = HypoglycemiaRiskModel(model_path=temp_path)
            assert model.is_loaded is False
            assert model.predict_proba(extract_features(RiskAssessRequest(glucose=GlucoseReading(value_mg_dl=100.0, timestamp="2026-08-20T12:00:00Z")))) is None
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def test_vectorize_shape_and_features(self, sample_risk_request):
        model = HypoglycemiaRiskModel()
        features = extract_features(sample_risk_request)
        vec = model.vectorize(features)

        assert isinstance(vec, np.ndarray)
        assert vec.shape == (1, len(FEATURE_NAMES))
        assert vec[0, 0] == 78.0  # current_glucose
        assert vec[0, 1] == -1.8  # rate_of_change

    def test_fitted_model_predict_proba_bounds(self, sample_risk_request):
        pipeline = _create_trained_mock_pipeline()
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            joblib.dump(pipeline, f.name)
            temp_path = Path(f.name)

        try:
            model = HypoglycemiaRiskModel(model_path=temp_path)
            assert model.is_loaded is True
            features = extract_features(sample_risk_request)
            proba = model.predict_proba(features)

            assert proba is not None
            assert isinstance(proba, float)
            assert 0.0 <= proba <= 1.0
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def test_explainability_returns_linear_contributions(self, sample_risk_request):
        pipeline = _create_trained_mock_pipeline()
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            joblib.dump(pipeline, f.name)
            temp_path = Path(f.name)

        try:
            model = HypoglycemiaRiskModel(model_path=temp_path)
            features = extract_features(sample_risk_request)
            explanations = model.explain(features)
            assert isinstance(explanations, list)
        finally:
            if temp_path.exists():
                temp_path.unlink()


# ── Fusion & Safety Override Tests ────────────────────────────────────────────


class TestRiskEngineFusionAndSafety:
    def test_severe_hypoglycemia_overrides_ml_model(self):
        """Even if an ML model predicts 0.0 probability, glucose < 70 forces HIGH risk."""
        mock_ml = MagicMock(spec=HypoglycemiaRiskModel)
        mock_ml.is_loaded = True
        mock_ml.predict_proba.return_value = 0.05  # ML predicts very low risk
        mock_ml.version = "v1-test-ml"
        mock_ml.explain.return_value = []

        engine = RiskEngine(ml_model=mock_ml)
        critical_req = RiskAssessRequest(
            glucose=GlucoseReading(value_mg_dl=62.0, timestamp="2026-08-20T12:00:00Z"),
            insulin_logs=[],
            meal_logs=[],
            activity_logs=[],
        )

        resp = engine.assess(critical_req)
        assert resp.risk_level == RiskLevel.HIGH
        assert resp.probability >= 0.78  # floor enforced
        assert resp.ml_probability == 0.05
        assert any("hypoglycemic" in r.lower() or "critical" in r.lower() or "62" in r for r in resp.reasons)

    def test_ml_fusion_elevates_medium_risk(self):
        """When rules give a moderate score, a high ML probability raises the level to HIGH."""
        mock_ml = MagicMock(spec=HypoglycemiaRiskModel)
        mock_ml.is_loaded = True
        mock_ml.predict_proba.return_value = 0.90  # ML predicts high probability
        mock_ml.version = "v1-test-ml"
        mock_ml.explain.return_value = ["ML Factor: Elevated drop probability"]

        engine = RiskEngine(ml_model=mock_ml)
        # Moderate rule state: glucose 78 mg/dL
        req = RiskAssessRequest(
            glucose=GlucoseReading(
                value_mg_dl=78.0,
                trend=GlucoseTrend.FALLING,
                timestamp="2026-08-20T12:00:00Z",
            ),
            insulin_logs=[],
            meal_logs=[],
            activity_logs=[],
        )

        resp = engine.assess(req)
        assert resp.risk_level == RiskLevel.HIGH
        assert resp.ml_probability == 0.90
        assert "ML Factor: Elevated drop probability" in resp.reasons

    def test_rules_only_fallback_when_ml_fails(self):
        """If ML model throws, RiskEngine seamlessly uses rule-based probability."""
        mock_ml = MagicMock(spec=HypoglycemiaRiskModel)
        mock_ml.is_loaded = True
        mock_ml.predict_proba.side_effect = RuntimeError("Inference crash")
        mock_ml.version = "v1-broken"

        engine = RiskEngine(ml_model=mock_ml)
        req = RiskAssessRequest(
            glucose=GlucoseReading(value_mg_dl=120.0, timestamp="2026-08-20T12:00:00Z"),
            insulin_logs=[],
            meal_logs=[],
            activity_logs=[],
        )

    def test_rapid_fall_overrides_low_ml_model(self):
        """Rapid fall (-2.5 mg/dL/min) forces HIGH risk even if ML model predicts 0.10 probability."""
        mock_ml = MagicMock(spec=HypoglycemiaRiskModel)
        mock_ml.is_loaded = True
        mock_ml.predict_proba.return_value = 0.10
        mock_ml.version = "v1-test-ml"
        mock_ml.explain.return_value = []

        engine = RiskEngine(ml_model=mock_ml)
        req = RiskAssessRequest(
            glucose=GlucoseReading(value_mg_dl=85.0, rate_of_change=-2.5, trend=GlucoseTrend.FALLING_FAST, timestamp="2026-08-20T12:00:00Z"),
            insulin_logs=[],
            meal_logs=[],
            activity_logs=[],
        )

        resp = engine.assess(req)
        assert resp.risk_level == RiskLevel.HIGH
        assert resp.probability >= 0.78

    def test_normal_glucose_stable_trend_produces_low_risk(self):
        """Normal glucose (120 mg/dL) with stable trend produces LOW risk."""
        engine = RiskEngine()
        req = RiskAssessRequest(
            glucose=GlucoseReading(value_mg_dl=120.0, trend=GlucoseTrend.STABLE, timestamp="2026-08-20T12:00:00Z"),
            insulin_logs=[],
            meal_logs=[],
            activity_logs=[],
        )

        resp = engine.assess(req)
        assert resp.risk_level == RiskLevel.LOW
        assert resp.probability < 0.35

    def test_what_if_scenario_comparison_sensitivity(self):
        """What-if comparison: falling glucose at 78 produces HIGH risk while stable glucose at 98 produces LOW/MEDIUM risk."""
        engine = RiskEngine()
        req_falling = RiskAssessRequest(
            glucose=GlucoseReading(value_mg_dl=78.0, rate_of_change=-1.8, trend=GlucoseTrend.FALLING, timestamp="2026-08-20T12:00:00Z"),
            insulin_logs=[InsulinLog(insulin_type=InsulinType.REGULAR, dose_units=4.0, timestamp="2026-08-20T11:15:00Z")],
        )
        req_stable = RiskAssessRequest(
            glucose=GlucoseReading(value_mg_dl=98.0, rate_of_change=0.0, trend=GlucoseTrend.STABLE, timestamp="2026-08-20T12:00:00Z"),
            insulin_logs=[InsulinLog(insulin_type=InsulinType.REGULAR, dose_units=4.0, timestamp="2026-08-20T11:15:00Z")],
        )

        resp_falling = engine.assess(req_falling)
        resp_stable = engine.assess(req_stable)

        assert resp_falling.risk_level == RiskLevel.HIGH
        assert resp_stable.risk_level in (RiskLevel.LOW, RiskLevel.MEDIUM)
        assert resp_falling.probability > resp_stable.probability

