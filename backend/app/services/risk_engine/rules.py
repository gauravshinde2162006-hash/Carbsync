"""Conservative rule-based safety layer for the Hypoglycemia Risk Engine.

Design philosophy:
  - Rules are the PRIMARY safety net. The ML layer enhances but never overrides them.
  - Each rule produces a risk_contribution score (0–5) and an optional human-readable reason.
  - Rules that detect objectively dangerous states (glucose < 70, rapid fall) force the
    final risk level to HIGH regardless of the ML score.
  - Language is calibrated: "approaching", "may", "estimated" — not "will" or "guarantees".
"""
from __future__ import annotations

from dataclasses import dataclass, field

from app.schemas.activity import ActivityIntensity
from app.schemas.insulin import InsulinType
from app.schemas.risk import RiskLevel
from app.services.risk_engine.features import RiskFeatures


@dataclass
class RuleEvaluation:
    rule_name: str
    triggered: bool
    risk_contribution: int   # 0 = no contribution; 1 = low; 2 = moderate; 3 = significant; 5 = critical
    reason: str | None = None  # Shown to user only when triggered
    force_level: RiskLevel | None = None  # If set, overrides the final level


@dataclass
class RuleResult:
    evaluations: list[RuleEvaluation] = field(default_factory=list)

    @property
    def total_score(self) -> int:
        return sum(e.risk_contribution for e in self.evaluations if e.triggered)

    @property
    def force_level(self) -> RiskLevel | None:
        """If any rule forces a level, return the most severe one."""
        levels = [e.force_level for e in self.evaluations if e.triggered and e.force_level]
        if RiskLevel.HIGH in levels:
            return RiskLevel.HIGH
        if RiskLevel.MEDIUM in levels:
            return RiskLevel.MEDIUM
        return None

    @property
    def reasons(self) -> list[str]:
        return [e.reason for e in self.evaluations if e.triggered and e.reason]


# ── Individual rules ───────────────────────────────────────────────────────────


def rule_critical_low_glucose(f: RiskFeatures) -> RuleEvaluation:
    """Glucose is already in the hypoglycemic range (< 70 mg/dL)."""
    triggered = f.current_glucose < 70.0
    return RuleEvaluation(
        rule_name="critical_low_glucose",
        triggered=triggered,
        risk_contribution=5 if triggered else 0,
        reason=(
            f"Glucose is in the hypoglycemic range ({f.current_glucose:.0f} mg/dL). "
            "Immediate attention may be needed."
        ) if triggered else None,
        force_level=RiskLevel.HIGH if triggered else None,
    )


def rule_approaching_low(f: RiskFeatures) -> RuleEvaluation:
    """Glucose is approaching the low range (70–80 mg/dL)."""
    triggered = 70.0 <= f.current_glucose <= 80.0
    return RuleEvaluation(
        rule_name="approaching_low",
        triggered=triggered,
        risk_contribution=2 if triggered else 0,
        reason=(
            f"Glucose is approaching the low range ({f.current_glucose:.0f} mg/dL)."
        ) if triggered else None,
    )


def rule_rapid_fall(f: RiskFeatures) -> RuleEvaluation:
    """Glucose is falling rapidly (> 2 mg/dL per minute)."""
    rate = f.effective_rate
    if rate is None:
        return RuleEvaluation(rule_name="rapid_fall", triggered=False, risk_contribution=0)
    triggered = rate < -2.0
    return RuleEvaluation(
        rule_name="rapid_fall",
        triggered=triggered,
        risk_contribution=4 if triggered else 0,
        reason=(
            f"Glucose is falling rapidly ({rate:.1f} mg/dL per minute). "
            "Hypoglycemia risk is estimated to be elevated."
        ) if triggered else None,
        force_level=RiskLevel.HIGH if triggered else None,
    )


def rule_significant_fall_in_low_range(f: RiskFeatures) -> RuleEvaluation:
    """Significant fall rate combined with glucose already in the lower-normal range."""
    rate = f.effective_rate
    if rate is None:
        return RuleEvaluation(rule_name="significant_fall_low_range", triggered=False, risk_contribution=0)
    triggered = rate < -1.5 and f.current_glucose < 90.0
    return RuleEvaluation(
        rule_name="significant_fall_low_range",
        triggered=triggered,
        risk_contribution=4 if triggered else 0,
        reason=(
            f"Glucose is falling ({rate:.1f} mg/dL per minute) "
            f"while already in the lower range ({f.current_glucose:.0f} mg/dL)."
        ) if triggered else None,
        force_level=RiskLevel.HIGH if triggered else None,
    )


def rule_moderate_fall(f: RiskFeatures) -> RuleEvaluation:
    """Moderate fall rate (1.0–1.5 mg/dL per min) in normal-low range."""
    rate = f.effective_rate
    if rate is None:
        return RuleEvaluation(rule_name="moderate_fall", triggered=False, risk_contribution=0)
    triggered = -1.5 <= rate < -1.0 and f.current_glucose < 100.0
    return RuleEvaluation(
        rule_name="moderate_fall",
        triggered=triggered,
        risk_contribution=2 if triggered else 0,
        reason=(
            f"Glucose trend is declining ({rate:.1f} mg/dL per minute)."
        ) if triggered else None,
    )


def rule_active_peak_insulin(f: RiskFeatures) -> RuleEvaluation:
    """Most recent insulin dose is within or near its peak action window."""
    ins = f.insulin
    if not ins.found or ins.profile is None:
        return RuleEvaluation(rule_name="active_peak_insulin", triggered=False, risk_contribution=0)

    # Trigger if insulin is in its active window AND glucose is below 100
    triggered = ins.is_still_active and f.current_glucose < 100.0
    contribution = 3 if ins.is_at_peak else (2 if ins.is_in_onset_window else 1)
    if not triggered:
        contribution = 0

    peak_label = "peak" if ins.is_at_peak else "active"
    return RuleEvaluation(
        rule_name="active_peak_insulin",
        triggered=triggered,
        risk_contribution=contribution,
        reason=(
            f"{ins.insulin_type.value} insulin ({ins.dose_units:.0f} units, "
            f"{ins.minutes_ago:.0f} min ago) is within its {peak_label} window "
            f"(onset {ins.profile.onset_minutes} min, peak {ins.profile.peak_minutes} min)."
        ) if triggered else None,
    )


def rule_nph_delayed_risk(f: RiskFeatures) -> RuleEvaluation:
    """NPH insulin has a prolonged action window — flag if in the 90 min to 8h range."""
    ins = f.insulin
    triggered = (
        ins.found
        and ins.insulin_type == InsulinType.NPH
        and ins.profile is not None
        and ins.profile.onset_minutes <= ins.minutes_ago <= ins.profile.duration_minutes
        and f.current_glucose < 120.0
    )
    return RuleEvaluation(
        rule_name="nph_delayed_risk",
        triggered=triggered,
        risk_contribution=2 if triggered else 0,
        reason=(
            f"NPH insulin ({ins.minutes_ago:.0f} min ago) has a prolonged action window "
            f"(onset ~{ins.profile.onset_minutes} min, duration up to {ins.profile.duration_minutes // 60}h). "
            "Risk may persist for several hours."
        ) if triggered else None,
    )


def rule_recent_activity(f: RiskFeatures) -> RuleEvaluation:
    """Recent physical activity increases glucose utilisation, lowering glucose further."""
    act = f.activity
    if not act.found:
        return RuleEvaluation(rule_name="recent_activity", triggered=False, risk_contribution=0)

    contribution = 1
    if act.intensity == ActivityIntensity.HIGH:
        contribution = 2
    elif act.duration_minutes >= 45:
        contribution = 2

    return RuleEvaluation(
        rule_name="recent_activity",
        triggered=True,
        risk_contribution=contribution,
        reason=(
            f"Recent {act.intensity.value.lower()}-intensity activity "
            f"({act.duration_minutes:.0f} min, {act.minutes_ago:.0f} min ago) "
            "may contribute to further glucose lowering."
        ),
    )


def rule_insulin_without_meal_offset(f: RiskFeatures) -> RuleEvaluation:
    """Active insulin without a recent meal to provide a carbohydrate offset."""
    ins = f.insulin
    triggered = (
        ins.found
        and ins.is_still_active
        and not f.meal.found
        and f.current_glucose < 100.0
    )
    return RuleEvaluation(
        rule_name="insulin_without_meal_offset",
        triggered=triggered,
        risk_contribution=1 if triggered else 0,
        reason=(
            "Active insulin detected without a recent meal to provide carbohydrate offset."
        ) if triggered else None,
    )


# ── Orchestrator ───────────────────────────────────────────────────────────────

_ALL_RULES = [
    rule_critical_low_glucose,
    rule_approaching_low,
    rule_rapid_fall,
    rule_significant_fall_in_low_range,
    rule_moderate_fall,
    rule_active_peak_insulin,
    rule_nph_delayed_risk,
    rule_recent_activity,
    rule_insulin_without_meal_offset,
]


def evaluate_rules(features: RiskFeatures) -> RuleResult:
    """Evaluate all safety rules against the feature set."""
    result = RuleResult()
    for rule_fn in _ALL_RULES:
        result.evaluations.append(rule_fn(features))
    return result


def score_to_level(score: int) -> RiskLevel:
    """Map a raw rule score to a risk level tier."""
    if score >= 6:
        return RiskLevel.HIGH
    if score >= 3:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW
