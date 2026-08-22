from __future__ import annotations

from app.schemas.carb import CarbDecomposeResponse, MealComponent
from app.services.nutrition_db import FoodItem, GenericCategory, NutritionDB

# Fuzzy score thresholds
_SCORE_EXACT = 100.0       # Perfect or near-perfect match
_SCORE_CONFIDENT = 85.0    # High-confidence match
_SCORE_PARTIAL = 65.0      # Plausible match — status: partial


class CarbEngine:
    """Decomposes Indian meal descriptions into structured carbohydrate data.

    Fallback chain (per spec):
        text lookup → fuzzy match → generic category → manual_required

    Photo recognition is scaffolded but not active in P0.
    """

    def __init__(self, nutrition_db: NutritionDB) -> None:
        self._db = nutrition_db

    # ── Public API ─────────────────────────────────────────────────────────────

    def decompose(self, meal_text: str | None, image_url: str | None = None, manual_carbs_g: float | None = None) -> CarbDecomposeResponse:
        """Run the full decomposition fallback chain."""

        # Path 0: User provided manual carb count — respect it
        if manual_carbs_g is not None:
            return self._manual_entry(manual_carbs_g, meal_text)

        # Path 1: Text lookup
        if meal_text:
            return self._lookup_by_text(meal_text)

        # Path 2: Photo recognition (scaffolded only)
        if image_url:
            return self._photo_not_available()

        # Path 3: No usable input
        return self._no_input_fallback()

    # ── Lookup strategies ──────────────────────────────────────────────────────

    def _lookup_by_text(self, text: str) -> CarbDecomposeResponse:
        # 1. Exact / alias match
        food = self._db.lookup_exact(text)
        if food is not None:
            return self._food_to_response(food, status="success")

        # 2. Fuzzy match — high confidence
        result = self._db.fuzzy_lookup(text, score_cutoff=_SCORE_PARTIAL)
        if result is not None:
            if result.score >= _SCORE_CONFIDENT:
                return self._food_to_response(
                    result.food,
                    status="success",
                    matched_via=result.matched_term,
                )
            else:
                # Partial match — return data but flag it
                return self._food_to_response(
                    result.food,
                    status="partial",
                    matched_via=result.matched_term,
                    message=f"Best match found: '{result.food.name}'. Verify this is the correct meal.",
                )

        # 3. Generic category fallback
        category = self._db.generic_category_lookup(text)
        if category is not None:
            return self._category_to_response(category, original_text=text)

        # 4. Cannot identify — ask for manual entry
        return CarbDecomposeResponse(
            status="manual_required",
            meal_name=text,
            components=[],
            total_carbs_g=None,
            estimated_range_g=None,
            confidence=None,
            estimated_gi=None,
            source_note="Meal not found in Carb Sync Indian food database.",
            message=(
                f"'{text}' could not be identified confidently. "
                "Please search for the meal or enter carbohydrates manually."
            ),
        )

    # ── Response builders ──────────────────────────────────────────────────────

    def _food_to_response(
        self,
        food: FoodItem,
        *,
        status: str,
        matched_via: str | None = None,
        message: str | None = None,
    ) -> CarbDecomposeResponse:
        components = [MealComponent(name=c.name, carbs_g=c.carbs_g) for c in food.components]
        note = food.source_note
        if matched_via:
            note += f" (Matched via: '{matched_via}')"
        return CarbDecomposeResponse(
            status=status,
            meal_name=food.name,
            components=components,
            total_carbs_g=food.total_carbs_g,
            estimated_range_g=(food.range_low_g, food.range_high_g),
            confidence=food.confidence,
            estimated_gi=food.estimated_gi,
            source_note=note,
            message=message,
            protein_g=food.protein_g,
            fat_g=food.fat_g,
        )

    def _category_to_response(self, category: GenericCategory, original_text: str) -> CarbDecomposeResponse:
        return CarbDecomposeResponse(
            status="partial",
            meal_name=f"{original_text} (generic estimate)",
            components=[
                MealComponent(
                    name=category.name,
                    carbs_g=category.estimated_total_carbs_g,
                )
            ],
            total_carbs_g=category.estimated_total_carbs_g,
            estimated_range_g=(category.range_low_g, category.range_high_g),
            confidence=category.confidence,
            estimated_gi=None,
            source_note=category.note,
            message=(
                f"Generic estimate used for '{original_text}'. "
                "Actual carbohydrates may vary. Consider searching for a more specific dish."
            ),
        )

    def _manual_entry(self, carbs_g: float, meal_text: str | None) -> CarbDecomposeResponse:
        return CarbDecomposeResponse(
            status="success",
            meal_name=meal_text or "Manual entry",
            components=[MealComponent(name="Manual entry", carbs_g=carbs_g)],
            total_carbs_g=carbs_g,
            estimated_range_g=None,
            confidence=None,  # User-provided — we don't assign a confidence
            estimated_gi=None,
            source_note="Carbohydrate value entered manually by user.",
            message="Using manually entered carbohydrate value.",
        )

    def _photo_not_available(self) -> CarbDecomposeResponse:
        return CarbDecomposeResponse(
            status="fallback",
            meal_name=None,
            components=[],
            total_carbs_g=None,
            estimated_range_g=None,
            confidence=None,
            estimated_gi=None,
            source_note="Photo recognition not available in this version.",
            message="Photo recognition is not available in Carb Sync P0. Please search for your meal by name.",
        )

    def _no_input_fallback(self) -> CarbDecomposeResponse:
        return CarbDecomposeResponse(
            status="manual_required",
            meal_name=None,
            components=[],
            total_carbs_g=None,
            estimated_range_g=None,
            confidence=None,
            estimated_gi=None,
            source_note="",
            message="No meal information provided. Please enter a meal name or carbohydrate amount.",
        )
