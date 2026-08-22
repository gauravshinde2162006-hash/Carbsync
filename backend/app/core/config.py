from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ── Application ─────────────────────────────────────────────────────────
    app_name: str = "Carb Sync"
    app_version: str = "0.1.0"
    debug: bool = False

    # Enables /api/v1/demo/* endpoints.  Set false in production.
    demo_mode: bool = True

    # ── CORS ─────────────────────────────────────────────────────────────────
    # Override with CORS_ORIGINS env var (comma-separated list) for deployment.
    # Do NOT use ["*"] in production. Add FRONTEND_URL to .env for custom origins.
    cors_origins: list[str] = Field(
        default=[
            "http://localhost:3000",
            "http://localhost:5173",
            "http://localhost:8080",     # Python http.server / npm serve
            "http://127.0.0.1:8080",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
            "null",                      # file:// origins sent as "null" by browsers
        ]
    )

    # ── Firebase (P1) ────────────────────────────────────────────────────────
    # Path to service account JSON (downloaded from Firebase Console).
    # If absent, Firebase features are disabled; P0 demo mode still works.
    firebase_credentials_path: str | None = None
    firebase_project_id: str | None = None

    # Set to "localhost:8080" when using the Firebase emulator suite locally.
    # Leave blank (None) for real Firebase.
    firebase_emulator_host: str | None = None

    # Maximum number of history records returned per query
    history_limit: int = 50

    # ── Data paths (relative to backend/ project root) ────────────────────────
    indian_foods_db_path: str = "data/indian_foods.json"
    demo_scenario_path: str = "data/demo_scenario.json"
    model_metadata_path: str = "models/risk_model_metadata.json"
    risk_model_path: str = "models/risk_model_v1.pkl"

    # ── Risk engine thresholds ────────────────────────────────────────────────
    # NOTE: These are configurable model assumptions — not absolute clinical truths.
    # Any change to these values should be reviewed against published clinical guidance.
    critical_glucose_threshold_mg_dl: float = 70.0   # Below this → always HIGH risk
    warning_glucose_threshold_mg_dl: float = 80.0    # Below this → at least MEDIUM
    falling_fast_mg_dl_per_min: float = -2.0         # Rate threshold for rapid fall
    falling_moderate_mg_dl_per_min: float = -1.5     # Moderate fall threshold
    activity_lookback_minutes: float = 120.0          # Window for "recent activity"
    meal_offset_lookback_minutes: float = 120.0       # Window for "meal offsets insulin"


settings = Settings()
