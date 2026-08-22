from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class MealLogEntry(BaseModel):
    """Represents a logged meal used as context in the risk assessment.

    This is distinct from MealDecomposeRequest (Carb Engine input).
    It holds the result of a previous carb decomposition — or a manual entry.
    """

    meal_text: str | None = Field(
        default=None,
        description="Free-text meal name as entered by the user.",
    )
    total_carbs_g: float | None = Field(
        default=None,
        ge=0.0,
        le=1000.0,
        description="Total carbohydrates in grams. Required for risk offset calculation.",
    )
    timestamp: datetime
    client_event_id: str | None = None
