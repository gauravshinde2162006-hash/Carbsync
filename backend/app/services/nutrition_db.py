from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz import fuzz, process

logger = logging.getLogger(__name__)

# ── Internal data models (not exposed to API layer) ────────────────────────────


@dataclass
class FoodComponent:
    name: str
    carbs_g: float


@dataclass
class FoodItem:
    id: str
    name: str
    aliases: list[str]
    serving_description: str
    serving_size_g: float
    components: list[FoodComponent]
    total_carbs_g: float
    range_low_g: float
    range_high_g: float
    protein_g: float
    fat_g: float
    estimated_gi: str
    confidence: float
    source_note: str


@dataclass
class GenericCategory:
    id: str
    name: str
    keywords: list[str]
    estimated_total_carbs_g: float
    range_low_g: float
    range_high_g: float
    confidence: float
    note: str


@dataclass
class FuzzyMatchResult:
    food: FoodItem
    score: float
    matched_term: str  # the alias/name that was matched


# ── NutritionDB ────────────────────────────────────────────────────────────────


class NutritionDB:
    """In-memory food database loaded once at startup.

    Never queries Firestore per ingredient — all lookups are in-process dict lookups
    or rapidfuzz fuzzy matches over a pre-built index.
    """

    _DEFAULT_DB_PATH = Path(__file__).parent.parent.parent / "data" / "indian_foods.json"

    def __init__(self, db_path: str | Path | None = None) -> None:
        path = Path(db_path) if db_path else self._DEFAULT_DB_PATH
        self._foods: dict[str, FoodItem] = {}
        self._index: dict[str, str] = {}  # normalised term → food id
        self._categories: list[GenericCategory] = []
        self._load(path)
        logger.info("NutritionDB loaded: %d foods, %d categories", len(self._foods), len(self._categories))

    # ── Loading ────────────────────────────────────────────────────────────────

    def _load(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Food database not found: {path}")

        with path.open(encoding="utf-8") as f:
            data = json.load(f)

        for raw in data.get("foods", []):
            components = [FoodComponent(**c) for c in raw.get("components", [])]
            item = FoodItem(
                id=raw["id"],
                name=raw["name"],
                aliases=raw.get("aliases", []),
                serving_description=raw.get("serving_description", ""),
                serving_size_g=raw.get("serving_size_g", 0),
                components=components,
                total_carbs_g=raw["total_carbs_g"],
                range_low_g=raw["range_low_g"],
                range_high_g=raw["range_high_g"],
                protein_g=raw.get("protein_g", 0.0),
                fat_g=raw.get("fat_g", 0.0),
                estimated_gi=raw.get("estimated_gi", "UNKNOWN"),
                confidence=raw["confidence"],
                source_note=raw.get("source_note", ""),
            )
            self._foods[item.id] = item
            # Index canonical name + all aliases
            self._index[self._norm(item.name)] = item.id
            for alias in item.aliases:
                self._index[self._norm(alias)] = item.id

        for raw in data.get("generic_categories", []):
            self._categories.append(
                GenericCategory(
                    id=raw["id"],
                    name=raw["name"],
                    keywords=raw.get("keywords", []),
                    estimated_total_carbs_g=raw["estimated_total_carbs_g"],
                    range_low_g=raw["range_low_g"],
                    range_high_g=raw["range_high_g"],
                    confidence=raw["confidence"],
                    note=raw.get("note", ""),
                )
            )

    # ── Public API ─────────────────────────────────────────────────────────────

    def lookup_exact(self, text: str) -> FoodItem | None:
        food_id = self._index.get(self._norm(text))
        return self._foods.get(food_id) if food_id else None

    def fuzzy_lookup(self, text: str, score_cutoff: float = 55.0) -> FuzzyMatchResult | None:
        if not self._index:
            return None
        result = process.extractOne(
            self._norm(text),
            list(self._index.keys()),
            scorer=fuzz.WRatio,
            score_cutoff=score_cutoff,
        )
        if result is None:
            return None
        matched_term, score, _ = result
        food_id = self._index[matched_term]
        return FuzzyMatchResult(
            food=self._foods[food_id],
            score=score,
            matched_term=matched_term,
        )

    def generic_category_lookup(self, text: str) -> GenericCategory | None:
        normalised = self._norm(text)
        for cat in self._categories:
            for keyword in cat.keywords:
                if keyword in normalised:
                    return cat
        return None

    def all_food_names(self) -> list[str]:
        return [f.name for f in self._foods.values()]

    # ── Helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _norm(text: str) -> str:
        return text.lower().strip()
