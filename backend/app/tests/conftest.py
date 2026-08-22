"""Shared pytest fixtures for Carb Sync test suite.

All fixtures are session-scoped where possible to avoid reloading the food
database on every test function (it's an I/O operation).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from app.services.carb_engine.engine import CarbEngine
from app.services.nutrition_db import NutritionDB
from app.services.recommendation_engine.engine import RecommendationEngine
from app.services.risk_engine.engine import RiskEngine

# Project root = backend/
_ROOT = Path(__file__).parent.parent.parent


@pytest.fixture(scope="session")
def nutrition_db() -> NutritionDB:
    """Load the real food database once for the entire test session."""
    return NutritionDB(_ROOT / "data" / "indian_foods.json")


@pytest.fixture(scope="session")
def carb_engine(nutrition_db: NutritionDB) -> CarbEngine:
    return CarbEngine(nutrition_db)


@pytest.fixture(scope="session")
def risk_engine() -> RiskEngine:
    return RiskEngine()  # No ML model in P0


@pytest.fixture(scope="session")
def recommendation_engine() -> RecommendationEngine:
    return RecommendationEngine()
