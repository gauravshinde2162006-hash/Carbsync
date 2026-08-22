"""History endpoint — GET /api/v1/history

Returns recent clinical log entries for the authenticated user.
The user_id is derived entirely from the verified Firebase token.
URL parameters and request bodies cannot influence which user's data is returned.

Security:
  - Requires valid Firebase ID token
  - Firestore subcollection query is always scoped to user.uid
  - Limit is server-controlled (config.history_limit)
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query

from app.core.config import settings
from app.dependencies import get_current_user, get_firestore_service
from app.schemas.auth import AuthenticatedUser
from app.schemas.history import HistoryResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get(
    "/history",
    response_model=HistoryResponse,
    summary="Get authenticated user's clinical history",
    description=(
        "Returns recent log entries for the authenticated user. "
        "The user identity is derived solely from the Firebase ID token — "
        "no user_id parameter is accepted. "
        "Returns an empty list if no history exists or Firestore is unavailable."
    ),
)
async def get_history(
    limit: int = Query(
        default=20,
        ge=1,
        le=100,
        description="Number of entries to return (max capped at server config).",
    ),
    user: AuthenticatedUser = Depends(get_current_user),
    firestore=Depends(get_firestore_service),
) -> HistoryResponse:

    # Cap limit at server-configured maximum
    effective_limit = min(limit, settings.history_limit)

    if firestore is None:
        logger.warning("History requested but Firestore unavailable for uid=%s", user.uid)
        return HistoryResponse(entries=[], total_count=0, user_uid=user.uid)

    history = firestore.get_history(uid=user.uid, limit=effective_limit)

    logger.info(
        "History returned: uid=%s entries=%d",
        user.uid,
        len(history.entries),
    )
    return history
