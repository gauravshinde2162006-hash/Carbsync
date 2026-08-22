"""Insulin pharmacokinetic profiles.

IMPORTANT: These values are configurable model assumptions derived from published
pharmacological literature. They are NOT clinically validated for any individual patient.
Insulin action varies significantly between individuals, injection sites, temperature,
and activity levels. Any change to these values should be reviewed against current
clinical guidance (e.g., ADA Standards of Medical Care in Diabetes).

Sources consulted:
- Levemir/NPH: Becker et al., Diabetes Care 2008
- Human Regular Insulin: Hirsch, N Engl J Med 2005
- Rapid-acting analogues: Siebenhofer et al., Cochrane Review 2004
"""
from __future__ import annotations

from dataclasses import dataclass

from app.schemas.insulin import InsulinType


@dataclass(frozen=True)
class InsulinProfile:
    """Pharmacokinetic parameters for a single insulin type.

    All time values are in minutes and represent TYPICAL population averages.
    Individual variation can be substantial.
    """

    insulin_type: InsulinType
    onset_minutes: int    # Approximate time to start of action
    peak_minutes: int     # Approximate time to peak glucose-lowering effect
    duration_minutes: int # Approximate total duration of action
    notes: str = ""


# NOTE: These are configurable defaults. Override via Settings if needed.
INSULIN_PROFILES: dict[InsulinType, InsulinProfile] = {
    InsulinType.NPH: InsulinProfile(
        insulin_type=InsulinType.NPH,
        onset_minutes=90,
        peak_minutes=300,    # 4–8h; using mid-range 5h
        duration_minutes=720, # 12h
        notes=(
            "Intermediate-acting human insulin. Widely used in India "
            "(Jan Aushadhi/Essential Medicines List). Delayed onset makes immediate "
            "post-injection hypoglycemia less common, but the extended action window "
            "requires vigilance up to 12 hours post-dose. Values: onset 1-2h, peak 4-8h."
        ),
    ),
    InsulinType.REGULAR: InsulinProfile(
        insulin_type=InsulinType.REGULAR,
        onset_minutes=30,
        peak_minutes=150,    # 2-4h; using mid-range 2.5h
        duration_minutes=360, # 5-8h; using mid-range 6h
        notes=(
            "Short-acting human insulin. Second most common regimen in India "
            "alongside NPH. Should be taken 30 min before meals for optimal effect. "
            "Values: onset 30-60min, peak 2-4h, duration 5-8h."
        ),
    ),
    InsulinType.RAPID_ACTING: InsulinProfile(
        insulin_type=InsulinType.RAPID_ACTING,
        onset_minutes=15,
        peak_minutes=60,    # 1-2h
        duration_minutes=240, # 3-5h; using mid-range 4h
        notes=(
            "Rapid-acting insulin analogues (Lispro/Humalog, Aspart/NovoRapid, "
            "Glulisine/Apidra). Less common in India due to cost, but used in "
            "urban centres. Values: onset 10-20min, peak 1-2h, duration 3-5h."
        ),
    ),
    InsulinType.UNKNOWN: InsulinProfile(
        insulin_type=InsulinType.UNKNOWN,
        onset_minutes=30,
        peak_minutes=150,
        duration_minutes=360,
        notes=(
            "Insulin type not specified. Defaulting to Regular insulin profile "
            "as the most common Indian T1D regimen. Update insulin type for accurate assessment."
        ),
    ),
}


def get_profile(insulin_type: InsulinType) -> InsulinProfile:
    """Return the pharmacokinetic profile for the given insulin type."""
    return INSULIN_PROFILES[insulin_type]
