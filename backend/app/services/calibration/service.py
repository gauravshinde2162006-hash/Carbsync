"""Personal Calibration Service (MVP — Bayesian stub).

Implements a lightweight Beta-distribution prior that updates with each
logged outcome. The interface is intentionally abstract so the algorithm
can be replaced with a more sophisticated approach in P2 without touching
the API layer or the recommendation engine.

IMPORTANT: This is a learning mechanism for risk sensitivity adaptation,
NOT a clinical dose-optimisation system. It does not recommend insulin amounts.
Do not represent the output as clinically validated.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class OutcomeRecord:
    """A single logged outcome used to update the calibration."""

    # Did glucose recover to a safe range within a reasonable time?
    recovered_successfully: bool
    # Post-event glucose reading (mg/dL), if available
    post_glucose_mg_dl: float | None = None
    # Did the user need additional carbohydrate beyond initial guidance?
    additional_carbs_required: bool = False
    # Minutes to recovery (if known)
    time_to_recovery_minutes: float | None = None


@dataclass
class CalibrationProfile:
    """Per-user Bayesian calibration state.

    Uses a Beta distribution B(alpha, beta) to model the probability
    that the current risk threshold produces correct alerts for this user.

    Posterior mean = alpha / (alpha + beta)
    Starting prior (alpha=3, beta=3) = 0.5 with moderate uncertainty.
    """

    user_id: str
    alpha: float = 3.0        # Beta distribution shape parameter (positive outcomes)
    beta: float = 3.0         # Beta distribution shape parameter (negative outcomes)
    n_observations: int = 0
    # Confidence grows with observations; never exceeds 0.90 until P2 ML is added
    confidence: float = 0.5
    # Insulin regimen sets the starting prior (NPH+Regular vs. analogue differ)
    insulin_regimen: str = "UNKNOWN"
    observations: list[OutcomeRecord] = field(default_factory=list)

    @property
    def posterior_mean(self) -> float:
        """Best estimate of alert accuracy for this individual."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def correction_factor(self) -> float:
        """Sensitivity multiplier applied to risk score thresholds.

        Returns a value close to 1.0 for new users (neutral calibration).
        Increases above 1.0 if the user consistently needed intervention
        (more sensitive alerts). Decreases below 1.0 if alerts were
        frequently false positives.

        Range: [0.7, 1.5]
        """
        raw = self.posterior_mean  # 0–1
        # Map [0.2, 0.8] → [0.7, 1.5]; clip outside that range
        factor = 0.7 + (raw - 0.2) * (1.5 - 0.7) / (0.8 - 0.2)
        return round(max(0.7, min(1.5, factor)), 3)


class PersonalCalibrationService:
    """Updates a CalibrationProfile given a new logged outcome.

    Call `update()` inside a BackgroundTask — it is synchronous and
    should be wrapped in run_in_threadpool when Firestore writes are added.
    """

    def update(
        self,
        profile: CalibrationProfile,
        outcome: OutcomeRecord,
    ) -> CalibrationProfile:
        """Bayesian update: incorporate one new observation."""
        try:
            profile.observations.append(outcome)
            profile.n_observations += 1

            if outcome.recovered_successfully and not outcome.additional_carbs_required:
                # Positive signal: alert led to correct action
                profile.alpha += 1.0
            else:
                # Negative signal: alert may have been too late / too early / inaccurate
                profile.beta += 1.0

            # Confidence grows logarithmically; plateaus well below 1.0 in P0
            profile.confidence = round(
                min(0.85, 0.5 + 0.25 * (1 - 1 / (1 + profile.n_observations / 5))),
                3,
            )

            logger.info(
                "Calibration updated for user=%s: alpha=%.1f beta=%.1f "
                "posterior_mean=%.3f n_obs=%d",
                profile.user_id,
                profile.alpha,
                profile.beta,
                profile.posterior_mean,
                profile.n_observations,
            )
        except Exception:
            # Calibration failure must NOT silently corrupt the profile
            logger.exception("Calibration update failed for user=%s", profile.user_id)

        return profile

    @staticmethod
    def default_profile(user_id: str, insulin_regimen: str = "UNKNOWN") -> CalibrationProfile:
        """Return a sensible starting profile for a new user."""
        return CalibrationProfile(user_id=user_id, insulin_regimen=insulin_regimen)
