"""Application factory for the AI Text Analyzer API. The folder map is in app/README.md.

SOLID: Dependency Inversion. This is the "composition root": the one place that builds the concrete objects (model
store, analyzer, rate limiter) and hands them to the code that uses them.

Flask is imported inside ``create_app`` so that the statistics and machine-learning packages can be used on their own,
for example from the Jupyter notebook, without Flask installed.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from flask import Flask

    from app.config import Settings


def create_app(settings: Settings | None = None) -> Flask:
    """Builds the web server: settings, the model, security and routes are plugged together here."""
    from flask import Flask
    from flask_cors import CORS

    from app.api.errors import register_error_handlers
    from app.api.routes import api
    from app.api.security import RateLimiter, install_security
    from app.config import Settings
    from app.services.analyzer import Analyzer
    from app.services.model_store import ModelNotAvailableError, ModelStore

    settings = settings or Settings.from_env()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.max_content_length
    dist = settings.frontend_dist
    app.config["FRONTEND_DIST"] = dist if dist is not None and (dist / "index.html").is_file() else None
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    try:
        store: ModelStore | None = ModelStore.load(settings.model_path)
        analyzer: Analyzer | None = Analyzer(store, settings.max_text_chars)
    except ModelNotAvailableError as exc:
        # The server still starts so /health can explain what is wrong; analysis endpoints answer 503.
        app.logger.warning("%s", exc)
        store, analyzer = None, None
    app.extensions["aita"] = {"settings": settings, "store": store, "analyzer": analyzer}

    CORS(app, resources={r"/api/*": {"origins": list(settings.cors_origins)}}, allow_headers=["Content-Type"])
    install_security(app, RateLimiter(settings.rate_limit_per_minute))
    register_error_handlers(app)
    app.register_blueprint(api)
    return app
