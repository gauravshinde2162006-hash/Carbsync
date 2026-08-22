"""Machine Learning Risk Model interface.

Provides an abstraction over the serialized StandardScaler + LogisticRegression
pipeline trained on glucose/insulin/meal/activity event sequences (OhioT1DM format).

Architecture:
  - Feature Vectorizer: extracts normalized numerical vector from RiskFeatures.
  - Inference: produces calibrated/uncalibrated probability of hypoglycemia within the prediction horizon.
  - Explainability: computes linear feature contributions (log-odds impact) for top factors.
  - Graceful Fallback: if the model file is not found, unreadable, or throws during inference,
    the model reports itself as unavailable and RiskEngine seamlessly uses the rule-based safety layer.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from app.services.risk_engine.features import RiskFeatures

logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    "current_glucose",
    "rate_of_change",
    "time_since_insulin",
    "insulin_dose",
    "recent_carbs",
    "activity_duration",
    "hour_of_day",
]


class HypoglycemiaRiskModel:
    """Logistic Regression ML wrapper for hypoglycemia risk prediction."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
    ) -> None:
        self.model_path = Path(model_path) if model_path else None
        self.metadata_path = Path(metadata_path) if metadata_path else None
        self._pipeline: Any = None
        self._metadata: dict[str, Any] = {}
        self._is_loaded: bool = False

        if self.model_path and self.model_path.exists():
            self._load()

    def _load(self) -> None:
        """Load pickled pipeline and metadata."""
        try:
            assert self.model_path is not None
            self._pipeline = joblib.load(self.model_path)
            self._is_loaded = True
            logger.info("Loaded ML risk model from %s", self.model_path)

            if self.metadata_path and self.metadata_path.exists():
                with open(self.metadata_path, "r", encoding="utf-8") as f:
                    self._metadata = json.load(f)
        except Exception:
            logger.exception("Failed to load ML risk model from %s", self.model_path)
            self._pipeline = None
            self._is_loaded = False

    @property
    def is_loaded(self) -> bool:
        """Return True if model artifact is loaded and ready for inference."""
        return self._is_loaded and self._pipeline is not None

    @property
    def version(self) -> str:
        """Return version string from metadata or default."""
        return self._metadata.get("version", "v1-logistic-regression" if self.is_loaded else "v0-rules-only")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    def vectorize(self, features: RiskFeatures) -> np.ndarray:
        """Transform RiskFeatures dataclass to a 2D numpy array [1, num_features]."""
        glucose = float(features.current_glucose)
        roc = float(features.effective_rate or 0.0)

        mins_insulin = float(features.insulin.minutes_ago) if features.insulin.found else 360.0
        dose = float(features.insulin.dose_units) if features.insulin.found else 0.0

        carbs = float(features.meal.total_carbs_g) if features.meal.found else 0.0
        activity = float(features.activity.duration_minutes) if features.activity.found else 0.0
        hour = float(features.hour_of_day)

        vec = np.array([[glucose, roc, mins_insulin, dose, carbs, activity, hour]], dtype=np.float64)
        return vec

    def predict_proba(self, features: RiskFeatures) -> float | None:
        """Return model-estimated risk probability in [0, 1] or None if unavailable."""
        if not self.is_loaded:
            return None
        try:
            x = self.vectorize(features)
            # Pipeline is expected to implement predict_proba
            proba = self._pipeline.predict_proba(x)[0, 1]
            return float(np.clip(proba, 0.0, 1.0))
        except Exception:
            logger.exception("Inference error in HypoglycemiaRiskModel.predict_proba")
            return None

    def explain(self, features: RiskFeatures, max_features: int = 3) -> list[str]:
        """Generate human-interpretable feature contribution notes if model is loaded."""
        if not self.is_loaded:
            return []
        try:
            # Check if model has linear coefficients (e.g. LogisticRegression)
            clf = getattr(self._pipeline, "named_steps", {}).get("clf", None)
            scaler = getattr(self._pipeline, "named_steps", {}).get("scaler", None)
            if clf is None or not hasattr(clf, "coef_"):
                return []

            x = self.vectorize(features)
            x_scaled = scaler.transform(x) if scaler else x
            coefs = clf.coef_[0]  # shape (n_features,)
            contributions = x_scaled[0] * coefs  # log-odds impact

            # Sort by highest risk contribution (positive values increase risk of hypoglycemia)
            sorted_indices = np.argsort(-contributions)
            reasons = []
            name_map = {
                "current_glucose": f"Current glucose level ({features.current_glucose:.0f} mg/dL)",
                "rate_of_change": f"Rate of glucose change ({features.effective_rate or 0.0:+.1f} mg/dL/min)",
                "time_since_insulin": f"Active insulin timing ({features.insulin.minutes_ago:.0f} min ago)" if features.insulin.found else None,
                "insulin_dose": f"Insulin dose magnitude ({features.insulin.dose_units:.1f} units)" if features.insulin.found else None,
                "recent_carbs": f"Recent carbohydrate intake ({features.meal.total_carbs_g:.0f}g)" if features.meal.found else None,
                "activity_duration": f"Physical activity ({features.activity.duration_minutes:.0f} min)" if features.activity.found else None,
                "hour_of_day": f"Time-of-day factor (hour {features.hour_of_day}:00)",
            }

            for idx in sorted_indices:
                feat_name = FEATURE_NAMES[idx]
                contrib = contributions[idx]
                desc = name_map.get(feat_name)
                if desc and contrib > 0.05:
                    reasons.append(f"ML Factor: {desc} elevates predicted risk (weight +{contrib:.2f}).")
                if len(reasons) >= max_features:
                    break

            return reasons
        except Exception:
            logger.debug("Explainability computation skipped due to exception")
            return []
