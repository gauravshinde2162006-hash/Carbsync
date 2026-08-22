"""Firebase Admin SDK initialization — singleton pattern.

This module initialises the Firebase Admin app exactly once and exposes:
  - get_firebase_app()       → the initialized app, or None if not configured
  - get_firestore_client()   → async Firestore client, or None
  - verify_id_token(token)   → decoded token dict

Graceful degradation: if FIREBASE_CREDENTIALS_PATH is absent or the SDK
fails to initialise, all functions return None. P0 demo endpoints remain
fully functional without credentials.

SECURITY NOTE: This module never handles user-supplied credentials. The
service account JSON lives only on the server. The frontend only holds
a short-lived ID token obtained directly from Firebase Auth.
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

_firebase_app = None
_firestore_client = None
_firebase_initialized = False


def init_firebase(credentials_path: str | None, project_id: str | None, emulator_host: str | None = None) -> None:
    """Initialize the Firebase Admin SDK. Called once from app lifespan.

    Safe to call even when credentials_path is None — in that case Firebase
    features are silently disabled and the app runs in demo-only mode.
    """
    global _firebase_app, _firestore_client, _firebase_initialized

    if _firebase_initialized:
        return

    _firebase_initialized = True

    if not credentials_path:
        logger.warning(
            "FIREBASE_CREDENTIALS_PATH not set. "
            "Firebase Auth and Firestore are disabled. "
            "P0 demo mode is still fully functional."
        )
        return

    try:
        import firebase_admin
        from firebase_admin import credentials as fb_credentials, firestore as fb_firestore

        if not os.path.exists(credentials_path):
            logger.error(
                "Firebase credentials file not found: %s. "
                "Firebase features disabled.",
                credentials_path,
            )
            return

        cred = fb_credentials.Certificate(credentials_path)
        kwargs: dict[str, Any] = {"credential": cred}
        if project_id:
            kwargs["project"] = project_id

        # Point at emulator if configured (for local testing)
        if emulator_host:
            os.environ["FIRESTORE_EMULATOR_HOST"] = emulator_host
            logger.info("Using Firestore emulator at %s", emulator_host)

        _firebase_app = firebase_admin.initialize_app(**kwargs)
        _firestore_client = fb_firestore.client(_firebase_app)

        logger.info(
            "Firebase Admin SDK initialized. Project: %s. Emulator: %s",
            project_id or "default",
            emulator_host or "none",
        )

    except Exception:
        logger.exception(
            "Firebase Admin SDK failed to initialize. "
            "Firebase features disabled. P0 demo mode is unaffected."
        )
        _firebase_app = None
        _firestore_client = None


def get_firebase_app():
    """Return the initialized Firebase app, or None if not configured."""
    return _firebase_app


def get_firestore_client():
    """Return the Firestore client, or None if Firebase is not configured."""
    return _firestore_client


def is_firebase_available() -> bool:
    """True if Firebase was successfully initialized."""
    return _firestore_client is not None


def verify_id_token(token: str) -> dict[str, Any] | None:
    """Verify a Firebase ID token and return the decoded claims.

    Returns None on any failure (invalid, expired, malformed).
    Never raises — callers are responsible for handling None.
    """
    if not _firebase_app:
        return None
    try:
        from firebase_admin import auth as fb_auth
        return fb_auth.verify_id_token(token, app=_firebase_app)
    except Exception as exc:
        logger.debug("Token verification failed: %s", exc)
        return None
