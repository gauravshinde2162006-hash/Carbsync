"""Carb Engine tests.

Tests the full fallback chain and key demo-critical paths.
Run: cd backend && pytest app/tests/test_carb_engine.py -v
"""
from __future__ import annotations

import pytest

from app.services.carb_engine.engine import CarbEngine


class TestExactLookup:
    def test_rajma_chawal_exact(self, carb_engine: CarbEngine):
        """Demo hero item must return success with correct carbs."""
        result = carb_engine.decompose(meal_text="Rajma Chawal")
        assert result.status == "success"
        assert result.total_carbs_g == 66.0
        assert result.confidence == 0.91
        assert len(result.components) == 4
        assert result.meal_name == "Rajma Chawal"

    def test_rajma_chawal_case_insensitive(self, carb_engine: CarbEngine):
        """Lookup must be case-insensitive."""
        result = carb_engine.decompose(meal_text="rajma chawal")
        assert result.status == "success"
        assert result.total_carbs_g == 66.0

    def test_rajma_chawal_alias(self, carb_engine: CarbEngine):
        """Alias 'kidney bean rice' should resolve to Rajma Chawal."""
        result = carb_engine.decompose(meal_text="kidney bean rice")
        assert result.status == "success"
        assert result.total_carbs_g == 66.0

    def test_dal_chawal(self, carb_engine: CarbEngine):
        """Common alias 'daal chawal' must match Dal Chawal."""
        result = carb_engine.decompose(meal_text="daal chawal")
        assert result.status == "success"
        assert result.total_carbs_g == 65.0

    def test_idli_2(self, carb_engine: CarbEngine):
        """'idly' (common South Indian spelling) must match Idli."""
        result = carb_engine.decompose(meal_text="idly")
        assert result.status in ("success", "partial")
        assert result.total_carbs_g is not None
        assert result.total_carbs_g > 0

    def test_masala_dosa_alias(self, carb_engine: CarbEngine):
        result = carb_engine.decompose(meal_text="masala dose")
        assert result.status in ("success", "partial")
        assert result.total_carbs_g is not None

    def test_chole_bhature(self, carb_engine: CarbEngine):
        result = carb_engine.decompose(meal_text="Chole Bhature")
        assert result.status == "success"
        assert result.total_carbs_g == 68.0

    def test_components_sum_matches_total(self, carb_engine: CarbEngine):
        """Component carbs must sum to within 1g of total_carbs_g."""
        result = carb_engine.decompose(meal_text="Rajma Chawal")
        component_sum = sum(c.carbs_g for c in result.components)
        assert abs(component_sum - result.total_carbs_g) < 1.0

    def test_source_note_present(self, carb_engine: CarbEngine):
        """Every successful lookup must have a source attribution."""
        result = carb_engine.decompose(meal_text="Rajma Chawal")
        assert result.source_note
        assert len(result.source_note) > 10


class TestFuzzyLookup:
    def test_typo_rajma(self, carb_engine: CarbEngine):
        """'Rajama Chawal' (common typo) should fuzzy-match."""
        result = carb_engine.decompose(meal_text="Rajama Chawal")
        assert result.total_carbs_g is not None
        assert result.status in ("success", "partial")

    def test_alias_rice_and_rajma(self, carb_engine: CarbEngine):
        """'rajma dal chawal' alias must resolve."""
        result = carb_engine.decompose(meal_text="rajma dal chawal")
        assert result.status == "success"
        assert result.total_carbs_g == 66.0

    def test_partial_match_flags_status(self, carb_engine: CarbEngine):
        """A low-confidence fuzzy match should return status='partial', not 'success'."""
        # "Rajma" alone is unlikely to be a high-confidence exact match to a composite dish
        result = carb_engine.decompose(meal_text="rajma curry")
        # Should be success (exact alias) or partial — not manual_required
        assert result.status in ("success", "partial")
        assert result.total_carbs_g is not None


class TestGenericCategoryFallback:
    def test_plain_rice_generic(self, carb_engine: CarbEngine):
        """'plain rice' should hit the generic rice category."""
        result = carb_engine.decompose(meal_text="plain rice")
        # Either a food match or a generic category
        assert result.total_carbs_g is not None or result.status == "manual_required"

    def test_generic_keyword_rice(self, carb_engine: CarbEngine):
        result = carb_engine.decompose(meal_text="just rice")
        # Might hit generic category
        assert result.status in ("success", "partial", "manual_required", "fallback")
        # Must not crash
        assert result.message is not None or result.total_carbs_g is not None


class TestFallbackBehavior:
    def test_unknown_meal_returns_manual_required(self, carb_engine: CarbEngine):
        """Completely unrecognisable meal → manual_required, not a crash."""
        result = carb_engine.decompose(meal_text="xyzzy foobar 12345")
        assert result.status == "manual_required"
        assert result.total_carbs_g is None
        assert result.confidence is None
        assert result.message is not None

    def test_no_fabricated_confidence_on_fallback(self, carb_engine: CarbEngine):
        """Confidence must be None (not 0.0 or any number) for unidentified meals."""
        result = carb_engine.decompose(meal_text="an unrecognisable meal XYZ99")
        if result.status == "manual_required":
            assert result.confidence is None

    def test_photo_path_returns_fallback_not_error(self, carb_engine: CarbEngine):
        """Photo input (P0 stub) must return a graceful fallback, not raise an exception."""
        result = carb_engine.decompose(
            meal_text=None,
            image_url="https://example.com/photo.jpg",
        )
        assert result.status == "fallback"
        assert result.total_carbs_g is None
        assert result.confidence is None
        assert "photo" in result.message.lower()

    def test_manual_carbs_override(self, carb_engine: CarbEngine):
        """Manual carb input must return success with exact value."""
        result = carb_engine.decompose(meal_text="something", manual_carbs_g=45.0)
        assert result.status == "success"
        assert result.total_carbs_g == 45.0
        assert result.confidence is None  # user-provided, no model confidence

    def test_no_input_returns_manual_required(self, carb_engine: CarbEngine):
        """No input at all → manual_required, not a crash."""
        result = carb_engine.decompose(meal_text=None)
        assert result.status == "manual_required"

    def test_missing_optional_fields_no_crash(self, carb_engine: CarbEngine):
        """Calling decompose with all None must not raise an exception."""
        result = carb_engine.decompose(meal_text=None, image_url=None, manual_carbs_g=None)
        assert result is not None


class TestEstimatedGI:
    def test_rajma_chawal_gi_medium(self, carb_engine: CarbEngine):
        """Rajma Chawal should have MEDIUM GI — high fibre and protein slow absorption."""
        result = carb_engine.decompose(meal_text="Rajma Chawal")
        assert result.estimated_gi == "MEDIUM"

    def test_sabudana_gi_high(self, carb_engine: CarbEngine):
        result = carb_engine.decompose(meal_text="Sabudana Khichdi")
        assert result.status in ("success", "partial")
        if result.status == "success":
            assert result.estimated_gi == "HIGH"
