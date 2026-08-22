"""Pydantic schema for an authenticated user derived from a verified Firebase token.

This is the only source of user identity in the backend. The uid is taken
directly from the Firebase-verified token — never from URL parameters,
query strings, or request bodies.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class AuthenticatedUser(BaseModel):
    """Represents a verified Firebase user.

    Populated by get_current_user() in dependencies.py after the ID token
    has been verified by the Firebase Admin SDK.
    """
    uid: str = Field(description="Firebase UID — immutable, globally unique user identifier.")
    email: str | None = Field(default=None, description="User's email address (may be absent for some auth providers).")
    display_name: str | None = Field(default=None, description="Display name from Firebase Auth profile.")
    email_verified: bool = Field(default=False, description="Whether the email address has been verified.")
