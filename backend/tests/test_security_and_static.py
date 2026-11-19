"""Rate limiter windows, and serving the built React app from Flask."""

import pytest

from app import create_app
from app.api.security import RateLimiter
from app.config import Settings


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_rate_limiter_allows_up_to_limit_then_blocks_then_resets():
    clock = FakeClock()
    limiter = RateLimiter(limit=2, window_seconds=60, clock=clock)
    assert limiter.check("a") is None and limiter.check("a") is None
    assert limiter.check("a") == 60
    clock.now += 45
    assert limiter.check("a") == 15  # seconds left in the window
    clock.now += 15
    assert limiter.check("a") is None  # new window


def test_rate_limiter_counts_clients_separately():
    limiter = RateLimiter(limit=1, window_seconds=60, clock=FakeClock())
    assert limiter.check("a") is None and limiter.check("b") is None
    assert limiter.check("a") is not None


def test_rate_limiter_disabled_when_limit_is_zero():
    limiter = RateLimiter(limit=0)
    assert all(limiter.check("a") is None for _ in range(100))


@pytest.fixture()
def static_client(tmp_path, model_file):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>app shell</html>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("do not serve", encoding="utf-8")
    return create_app(Settings(model_path=model_file, frontend_dist=dist, rate_limit_per_minute=0)).test_client()


def test_root_and_client_side_routes_serve_the_app_shell(static_client):
    assert b"app shell" in static_client.get("/").data
    assert b"app shell" in static_client.get("/statistics").data


def test_real_static_files_are_served(static_client):
    assert static_client.get("/assets/app.js").data == b"console.log(1)"


def test_path_traversal_cannot_escape_the_dist_folder(static_client):
    r = static_client.get("/..%2Fsecret.txt")
    assert b"do not serve" not in r.data
    r = static_client.get("/../secret.txt")
    assert b"do not serve" not in r.data


def test_api_errors_stay_json_even_when_the_frontend_is_served(static_client):
    r = static_client.get("/api/v1/nope")
    assert r.status_code == 404 and r.headers["Content-Type"].startswith("application/problem+json")
    assert static_client.get("/api/v1/analyses").status_code == 405


def test_app_pages_get_a_content_security_policy(static_client):
    csp = static_client.get("/").headers["Content-Security-Policy"]
    assert "default-src 'self'" in csp and "frame-ancestors 'none'" in csp
