"""Runtime configuration, read from environment variables (never hard-coded secrets; there are none).

SOLID: configuration is kept apart from the code (environment variables), so settings change without edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_ROOT.parent


@dataclass(frozen=True)
class Settings:
    """All settings in one place; each can be changed with an AITA_* environment variable."""
    model_path: Path = BACKEND_ROOT / "models" / "model.json"
    # Browser origins allowed to call the API (the Vite dev server by default).
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")
    # Per client address; 0 disables. Sized so dragging a Bayes-lab slider (about 4 requests/second) cannot trip it.
    rate_limit_per_minute: int = 300
    max_text_chars: int = 100_000  # about 16,000 words
    max_content_length: int = 400_000  # bytes for JSON requests; larger bodies are refused with 413
    max_upload_bytes: int = 5_000_000  # largest PDF or Word file accepted
    frontend_dist: Path | None = None  # when set and present, Flask also serves the built React app

    @classmethod
    def from_env(cls) -> Settings:
        """Reads the environment variables, falling back to the defaults."""
        defaults = cls()
        dist = os.environ.get("AITA_FRONTEND_DIST", str(PROJECT_ROOT / "frontend" / "dist"))
        origins = os.environ.get("AITA_CORS_ORIGINS")
        return cls(
            model_path=Path(os.environ.get("AITA_MODEL_PATH", defaults.model_path)),
            cors_origins=tuple(o.strip() for o in origins.split(",") if o.strip()) if origins else defaults.cors_origins,
            rate_limit_per_minute=int(os.environ.get("AITA_RATE_LIMIT_PER_MINUTE", defaults.rate_limit_per_minute)),
            max_text_chars=int(os.environ.get("AITA_MAX_TEXT_CHARS", defaults.max_text_chars)),
            max_content_length=int(os.environ.get("AITA_MAX_CONTENT_LENGTH", defaults.max_content_length)),
            max_upload_bytes=int(os.environ.get("AITA_MAX_UPLOAD_BYTES", defaults.max_upload_bytes)),
            frontend_dist=Path(dist),
        )
