"""Carb Sync FastAPI application factory.

Startup sequence:
  1. Initialise Firebase Admin SDK (non-fatal if credentials absent)
  2. Create FirestoreService (wraps Firestore client — None-safe)
  3. Load ICMR-NIN Indian food database into in-memory NutritionDB
  4. Initialise CarbEngine, RiskEngine, RecommendationEngine
  5. Register all API routers
  6. Add CORS middleware

The lifespan context manager ensures all resources are available before the
first request is handled and cleaned up gracefully on shutdown.

Graceful degradation:
  - Missing Firebase credentials → Auth and Firestore disabled; demo mode unaffected
  - Firebase SDK error → same degradation; error logged; startup continues
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.firebase import init_firebase, get_firestore_client
from app.core.logging_config import configure_logging
from app.dependencies import _set_engines, _set_firestore_service
from app.services.carb_engine.engine import CarbEngine
from app.services.firestore.client import FirestoreService
from app.services.nutrition_db import NutritionDB
from app.services.recommendation_engine.engine import RecommendationEngine
from app.services.risk_engine.engine import RiskEngine

# P0 routers
from app.api.v1 import health, carb, risk, recommendation, demo
# P1 routers
from app.api.v1 import log as log_router
from app.api.v1 import history as history_router
from app.api.v1 import outcomes as outcomes_router

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load all resources at startup; clean up at shutdown."""
    logger.info("Carb Sync starting up (demo_mode=%s)...", settings.demo_mode)

    # ── P1: Firebase Admin SDK (non-fatal) ────────────────────────────────────
    init_firebase(
        credentials_path=settings.firebase_credentials_path,
        project_id=settings.firebase_project_id,
        emulator_host=settings.firebase_emulator_host,
    )
    firestore_client = get_firestore_client()
    firestore_service = FirestoreService(firestore_client)
    _set_firestore_service(firestore_service)

    # ── P0: Clinical engines ──────────────────────────────────────────────────
    nutrition_db = NutritionDB(settings.indian_foods_db_path)
    carb_engine = CarbEngine(nutrition_db)
    risk_engine = RiskEngine()
    recommendation_engine = RecommendationEngine()

    _set_engines(nutrition_db, carb_engine, risk_engine, recommendation_engine)
    logger.info("All engines initialised successfully.")

    yield

    logger.info("Carb Sync shutting down.")


# ── App factory ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Carb Sync API",
    version=settings.app_version,
    description=(
        "Decision-support backend for Type 1 Diabetes patients in India. "
        "Combines Indian meal carb estimation (ICMR-NIN) with hypoglycemia "
        "risk estimation and explainable recommendations.\n\n"
        "**Important**: This is a decision-support tool. All outputs are advisory. "
        "Nothing in this API constitutes medical advice or automated insulin dosing."
    ),
    contact={
        "name": "Team Cltr+Alt+Deliv",
        "url": "https://innovate4impact.org",
    },
    lifespan=lifespan,
)

# ── CORS ───────────────────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── P0 Routers ─────────────────────────────────────────────────────────────────

app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(carb.router, prefix="/api/v1/carb", tags=["Carb Engine"])
app.include_router(risk.router, prefix="/api/v1/risk", tags=["Risk Engine"])
app.include_router(recommendation.router, prefix="/api/v1", tags=["Recommendation Engine"])
app.include_router(demo.router, prefix="/api/v1/demo", tags=["Demo"])

# ── P1 Routers (authenticated + persisted) ────────────────────────────────────

app.include_router(log_router.router, prefix="/api/v1", tags=["Log (Authenticated)"])
app.include_router(history_router.router, prefix="/api/v1", tags=["History (Authenticated)"])
app.include_router(outcomes_router.router, prefix="/api/v1", tags=["Outcomes (Authenticated)"])
