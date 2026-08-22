from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class InsulinType(str, Enum):
    NPH = "NPH"                   # Intermediate-acting; used widely in India via Jan Aushadhi
    REGULAR = "REGULAR"           # Short-acting human insulin; most common Indian T1D regimen
    RAPID_ACTING = "RAPID_ACTING" # Analogues (Lispro, Aspart, Glulisine)
    UNKNOWN = "UNKNOWN"           # Patient unsure or not recorded


class InsulinLog(BaseModel):
    insulin_type: InsulinType
    dose_units: float = Field(
        ...,
        gt=0.0,
        le=200.0,
        description="Dose in international units (IU).",
    )
    timestamp: datetime = Field(
        ...,
        description="Time the injection was administered.",
    )
    client_event_id: str | None = Field(
        default=None,
        description="Optional client-generated idempotency key (Phase 2).",
    )
