from __future__ import annotations

from fastapi import APIRouter

router = APIRouter()


@router.get("/health", tags=["health"])
async def health_check() -> dict:
    """Basic liveness probe. Returns 200 if the application is running."""
    return {
        "status": "ok",
        "service": "Carb Sync API",
        "version": "0.1.0",
    }
