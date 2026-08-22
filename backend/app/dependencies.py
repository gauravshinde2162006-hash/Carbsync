"""Dependency injection providers for FastAPI routes.

P0 engines are initialised once during app lifespan (see main.py) and stored here.
P1 adds:
  - get_current_user()          → verified Firebase user (raises 401 if invalid)
  - get_current_user_optional() → verified user or None (for demo-compat routes)
  - get_firestore_service()     → FirestoreService instance (None-safe)

Authentication contract:
  - Token arrives as "Authorization: Bearer <id_token>" header
  - Firebase Admin SDK verifies the token (signature, expiry, issuer)
  - UID is extracted from the verified token — NEVER from request body/URL
  - Protected routes use: user = Depends(get_current_user)
"""
from __future__ import annotations

import logging

from fastapi import Depends, Header, HTTPException, status

from app.schemas.auth import AuthenticatedUser
from app.services.carb_engine.engine import CarbEngine
from app.services.nutrition_db import NutritionDB
from app.services.recommendation_engine.engine import RecommendationEngine
from app.services.risk_engine.engine import RiskEngine

logger = logging.getLogger(__name__)

# ── P0 engine registry (set by main.py lifespan) ──────────────────────────────

_nutrition_db: NutritionDB | None = None
_carb_engine: CarbEngine | None = None
_risk_engine: RiskEngine | None = None
_recommendation_engine: RecommendationEngine | None = None

# ── P1 Firestore registry (set by main.py lifespan) ──────────────────────────

_firestore_service = None  # FirestoreService | None


# ── Setters (called only from main.py lifespan) ────────────────────────────────

def _set_engines(
    nutrition_db: NutritionDB,
    carb_engine: CarbEngine,
    risk_engine: RiskEngine,
    recommendation_engine: RecommendationEngine,
) -> None:
    global _nutrition_db, _carb_engine, _risk_engine, _recommendation_engine
    _nutrition_db = nutrition_db
    _carb_engine = carb_engine
    _risk_engine = risk_engine
    _recommendation_engine = recommendation_engine


def _set_firestore_service(service) -> None:
    global _firestore_service
    _firestore_service = service


# ── P0 FastAPI dependency getters ─────────────────────────────────────────────

def get_carb_engine() -> CarbEngine:
    if _carb_engine is None:
        raise RuntimeError("CarbEngine not initialised. Startup incomplete.")
    return _carb_engine


def get_risk_engine() -> RiskEngine:
    if _risk_engine is None:
        raise RuntimeError("RiskEngine not initialised. Startup incomplete.")
    return _risk_engine


def get_recommendation_engine() -> RecommendationEngine:
    if _recommendation_engine is None:
        raise RuntimeError("RecommendationEngine not initialised. Startup incomplete.")
    return _recommendation_engine


def get_nutrition_db() -> NutritionDB:
    if _nutrition_db is None:
        raise RuntimeError("NutritionDB not initialised. Startup incomplete.")
    return _nutrition_db


# ── P1 FastAPI dependency getters ─────────────────────────────────────────────

def get_firestore_service():
    """Return the FirestoreService instance.

    Always returns an instance — if Firestore is unconfigured the service
    returns empty/None from every method (graceful degradation).
    """
    return _firestore_service


def _extract_bearer_token(authorization: str | None) -> str | None:
    """Parse 'Bearer <token>' from Authorization header. Returns token or None."""
    if not authorization:
        return None
    parts = authorization.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    return parts[1].strip() or None


async def get_current_user(
    authorization: str | None = Header(default=None),
) -> AuthenticatedUser:
    """Verify Firebase ID token and return the authenticated user.

    Raises HTTP 401 for:
      - Missing Authorization header
      - Malformed header (not 'Bearer <token>')
      - Invalid token (wrong signature, wrong issuer)
      - Expired token
      - Firebase not configured (503)

    The UID in the returned AuthenticatedUser is the ONLY identity source
    used by protected routes — never accept uid from the request body.
    """
    from app.core.firebase import is_firebase_available, verify_id_token

    token = _extract_bearer_token(authorization)

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or malformed Authorization header. Expected: Bearer <firebase_id_token>",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not is_firebase_available():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Firebase authentication is not configured on this server. "
                "Set FIREBASE_CREDENTIALS_PATH in .env and restart."
            ),
        )

    decoded = verify_id_token(token)

    if decoded is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token verification failed. The token may be expired or invalid.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return AuthenticatedUser(
        uid=decoded["uid"],
        email=decoded.get("email"),
        display_name=decoded.get("name"),
        email_verified=decoded.get("email_verified", False),
    )


async def get_current_user_optional(
    authorization: str | None = Header(default=None),
) -> AuthenticatedUser | None:
    """Like get_current_user but returns None instead of raising.

    Used by endpoints that work both authenticated and unauthenticated
    (e.g., demo endpoint that logs to Firestore if a user is signed in,
    but still runs without auth for judges).
    """
    try:
        return await get_current_user(authorization)
    except HTTPException:
        return None
