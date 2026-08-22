from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class GlucoseTrend(str, Enum):
    FALLING_FAST = "FALLING_FAST"   # < -2 mg/dL per minute
    FALLING = "FALLING"             # -2 to -1 mg/dL per minute
    STABLE = "STABLE"               # -1 to +1 mg/dL per minute
    RISING = "RISING"               # +1 to +2 mg/dL per minute
    RISING_FAST = "RISING_FAST"     # > +2 mg/dL per minute


class GlucoseReading(BaseModel):
    value_mg_dl: float = Field(
        ...,
        ge=20.0,
        le=600.0,
        description="Current blood glucose in mg/dL. Valid CGM/fingerstick range.",
    )
    timestamp: datetime
    rate_of_change: float | None = Field(
        default=None,
        description="mg/dL per minute. Negative = falling. Provide if available (e.g., CGM arrow).",
    )
    trend: GlucoseTrend | None = Field(
        default=None,
        description="Categorical trend label. Derived from rate_of_change if not provided.",
    )
