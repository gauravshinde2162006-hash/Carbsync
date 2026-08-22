from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class MealDecomposeRequest(BaseModel):
    meal_text: str | None = Field(
        default=None,
        description="Free-text meal name (e.g., 'Rajma Chawal'). Primary P0 input.",
        examples=["Rajma Chawal", "2 rotis and dal tadka", "Masala Dosa"],
    )
    image_url: str | None = Field(
        default=None,
        description="URL to uploaded meal photo. Feature scaffolded; not active in P0.",
    )
    manual_carbs_g: float | None = Field(
        default=None,
        ge=0.0,
        le=500.0,
        description="User-provided manual carb override in grams.",
    )


# Alias so API layer can import either name
CarbDecomposeRequest = MealDecomposeRequest


class MealComponent(BaseModel):
    name: str
    carbs_g: float


class CarbDecomposeResponse(BaseModel):
    status: Literal["success", "partial", "fallback", "manual_required"]
    meal_name: str | None = None
    components: list[MealComponent] = Field(default_factory=list)
    total_carbs_g: float | None = None
    estimated_range_g: tuple[float, float] | None = None
    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence in the carb estimate. None if unidentified — never fabricated.",
    )
    estimated_gi: str | None = Field(
        default=None,
        description="Estimated glycaemic index category (LOW/MEDIUM/HIGH). Labelled as estimated.",
    )
    source_note: str = Field(
        default="",
        description="Attribution for the nutritional values shown.",
    )
    message: str | None = Field(
        default=None,
        description="Human-readable message for fallback/partial states.",
    )
    protein_g: float | None = None
    fat_g: float | None = None
