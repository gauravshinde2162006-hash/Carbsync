"""History schemas for GET /api/v1/history."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class HistoryEntry(BaseModel):
    """A single summarized log entry for display in Dashboard / Trends."""
    log_id: str
    timestamp: datetime
    glucose_mg_dl: float | None = None
    glucose_trend: str | None = None
    risk_level: str | None = None
    risk_probability: float | None = None
    meal_text: str | None = None
    total_carbs_g: float | None = None
    recommendation_summary: str | None = None
    has_outcome: bool = Field(default=False, description="True if an outcome was logged for this event.")


class HistoryResponse(BaseModel):
    """Response for GET /api/v1/history."""
    entries: list[HistoryEntry]
    total_count: int
    user_uid: str
    disclaimer: str = Field(
        default=(
            "This history is for personal reference only. "
            "It does not constitute a clinical record. "
            "Always consult your diabetes care team for clinical decisions."
        )
    )
