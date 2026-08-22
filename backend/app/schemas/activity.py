from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ActivityType(str, Enum):
    WALKING = "WALKING"
    RUNNING = "RUNNING"
    CYCLING = "CYCLING"
    STRENGTH = "STRENGTH"
    YOGA = "YOGA"
    SWIMMING = "SWIMMING"
    OTHER = "OTHER"


class ActivityIntensity(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"


class ActivityLog(BaseModel):
    activity_type: ActivityType
    duration_minutes: float = Field(..., gt=0.0, le=720.0)
    intensity: ActivityIntensity = ActivityIntensity.MODERATE
    timestamp: datetime = Field(
        ...,
        description="Time the activity started.",
    )
    client_event_id: str | None = None
