"""Feature extraction for the risk engine.

Transforms raw API input (RiskAssessRequest) into a flat feature struct
that the rule layer and ML layer both consume. This decouples the API contract
from the internal risk computation — swap the ML model without touching the API.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from app.schemas.activity import ActivityIntensity, ActivityLog
from app.schemas.glucose import GlucoseTrend
from app.schemas.insulin import InsulinLog, InsulinType
from app.schemas.meal import MealLogEntry
from app.schemas.risk import RiskAssessRequest
from app.services.risk_engine.insulin_profiles import InsulinProfile, get_profile


def _now() -> datetime:
    return datetime.now(tz=timezone.utc)


def _minutes_ago(ts: datetime) -> float:
    """Return how many minutes ago a timestamp occurred. Always positive."""
    now = _now()
    # Handle naive datetimes from tests
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    delta = now - ts
    return max(0.0, delta.total_seconds() / 60.0)


@dataclass
class ActiveInsulinInfo:
    """Derived state of the most-recent insulin dose."""

    found: bool = False
    insulin_type: InsulinType = InsulinType.UNKNOWN
    dose_units: float = 0.0
    minutes_ago: float = 0.0
    profile: InsulinProfile | None = None
    is_in_onset_window: bool = False    # Between onset and peak
    is_at_peak: bool = False            # Within ±30 min of peak
    is_still_active: bool = False       # Within duration


@dataclass
class RecentActivityInfo:
    found: bool = False
    minutes_ago: float = 0.0
    duration_minutes: float = 0.0
    intensity: ActivityIntensity = ActivityIntensity.MODERATE


@dataclass
class RecentMealInfo:
    found: bool = False
    minutes_ago: float = 0.0
    total_carbs_g: float = 0.0


@dataclass
class RiskFeatures:
    """Flat feature vector fed to both rule layer and ML layer."""

    # Glucose
    current_glucose: float
    rate_of_change: float | None          # mg/dL per minute; None if not provided
    trend: GlucoseTrend | None

    # Insulin
    insulin: ActiveInsulinInfo

    # Meal (most recent within lookback window)
    meal: RecentMealInfo

    # Activity (most recent within lookback window)
    activity: RecentActivityInfo

    # Context
    hour_of_day: int

    # Data completeness (0–1): used for confidence calculation
    data_completeness: float

    @property
    def effective_rate(self) -> float | None:
        """Return rate_of_change, or infer from trend if rate is absent."""
        if self.rate_of_change is not None:
            return self.rate_of_change
        if self.trend is GlucoseTrend.FALLING_FAST:
            return -2.5
        if self.trend is GlucoseTrend.FALLING:
            return -1.5
        if self.trend is GlucoseTrend.RISING:
            return 1.5
        if self.trend is GlucoseTrend.RISING_FAST:
            return 2.5
        return 0.0  # STABLE or unknown

    @property
    def slope_15m(self) -> float:
        """Estimated 15-minute glucose change (mg/dL)."""
        rate = self.effective_rate or 0.0
        return rate * 15.0

    @property
    def slope_30m(self) -> float:
        """Estimated 30-minute glucose change (mg/dL)."""
        rate = self.effective_rate or 0.0
        return rate * 30.0

    @property
    def is_precipitous_drop(self) -> bool:
        """True if short-term slope predicts a drop > 45 mg/dL in 30 minutes."""
        return self.slope_30m <= -45.0



# ── Feature extraction ─────────────────────────────────────────────────────────


def extract_features(
    request: RiskAssessRequest,
    meal_lookback_min: float = 120.0,
    activity_lookback_min: float = 120.0,
) -> RiskFeatures:
    """Build a RiskFeatures struct from a RiskAssessRequest."""

    signals_present = 1  # glucose is always present

    # ── Insulin ────────────────────────────────────────────────────────────────
    insulin_info = ActiveInsulinInfo()
    if request.insulin_logs:
        signals_present += 1
        # Use the most recent log
        most_recent = max(request.insulin_logs, key=lambda l: l.timestamp)
        profile = get_profile(most_recent.insulin_type)
        mins = _minutes_ago(most_recent.timestamp)

        insulin_info = ActiveInsulinInfo(
            found=True,
            insulin_type=most_recent.insulin_type,
            dose_units=most_recent.dose_units,
            minutes_ago=mins,
            profile=profile,
            is_in_onset_window=profile.onset_minutes <= mins <= profile.peak_minutes,
            is_at_peak=abs(mins - profile.peak_minutes) <= 30,
            is_still_active=mins <= profile.duration_minutes,
        )

    # ── Meal ───────────────────────────────────────────────────────────────────
    meal_info = RecentMealInfo()
    recent_meals = [
        m for m in request.meal_logs
        if _minutes_ago(m.timestamp) <= meal_lookback_min and m.total_carbs_g is not None
    ]
    if recent_meals:
        signals_present += 1
        most_recent_meal = max(recent_meals, key=lambda m: m.timestamp)
        meal_info = RecentMealInfo(
            found=True,
            minutes_ago=_minutes_ago(most_recent_meal.timestamp),
            total_carbs_g=most_recent_meal.total_carbs_g or 0.0,
        )

    # ── Activity ───────────────────────────────────────────────────────────────
    activity_info = RecentActivityInfo()
    recent_activity = [
        a for a in request.activity_logs
        if _minutes_ago(a.timestamp) <= activity_lookback_min
    ]
    if recent_activity:
        signals_present += 1
        most_recent_act = max(recent_activity, key=lambda a: a.timestamp)
        activity_info = RecentActivityInfo(
            found=True,
            minutes_ago=_minutes_ago(most_recent_act.timestamp),
            duration_minutes=most_recent_act.duration_minutes,
            intensity=most_recent_act.intensity,
        )

    # Rate of change signal
    if request.glucose.rate_of_change is not None or request.glucose.trend is not None:
        signals_present += 1

    completeness = min(1.0, signals_present / 5.0)

    return RiskFeatures(
        current_glucose=request.glucose.value_mg_dl,
        rate_of_change=request.glucose.rate_of_change,
        trend=request.glucose.trend,
        insulin=insulin_info,
        meal=meal_info,
        activity=activity_info,
        hour_of_day=_now().hour,
        data_completeness=completeness,
    )
