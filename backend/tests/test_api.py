"""HTTP contract: status codes, problem+json errors, validation, and security controls."""

import pytest

from app import create_app
from app.config import Settings


@pytest.fixture()
def client(model_file):
    app = create_app(Settings(model_path=model_file, rate_limit_per_minute=1000, cors_origins=("http://localhost:5173",)))
    return app.test_client()


def _post(client, payload, **kw):
    return client.post("/api/v1/analyses", json=payload, **kw)


def _assert_problem(r, status, type_suffix):
    assert r.status_code == status
    assert r.headers["Content-Type"].startswith("application/problem+json")
    body = r.get_json()
    assert body["status"] == status and body["type"].endswith(type_suffix) and body["title"] and body["detail"]
    return body


# ---------------------------------------------------------------- happy paths
def test_health_reports_model_loaded(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.get_json() == {"status": "ok", "model_loaded": True}


def test_model_endpoint_exposes_the_statistics_report(client):
    r = client.get("/api/v1/model")
    body = r.get_json()
    assert r.status_code == 200
    assert {"settings", "split", "descriptive", "hypothesis_tests", "evaluation", "histograms", "features"} <= body.keys()
    assert body["features"][0]["name"] == "avg_sentence_length"
    assert "params" in body["model"]  # the Naive Bayes baseline, kept for the Bayes walkthrough
    assert body["boosted"]["n_features"] == len(body["features"]) == 18
    assert body["word_table"]["rows"] and body["feature_families"]


def test_analysis_success(client, ai_like_text):
    r = _post(client, {"text": ai_like_text})
    body = r.get_json()
    assert r.status_code == 200
    assert r.headers["Content-Type"].startswith("application/json")
    assert 0 <= body["score"]["probability_ai"] <= 1
    assert body["disclaimer"]


def test_analysis_accepts_prior_override(client, ai_like_text):
    r = _post(client, {"text": ai_like_text, "prior_ai": 0.2})
    assert r.status_code == 200 and r.get_json()["explanation"]["prior_ai"] == 0.2


def test_bayes_calculation_matches_the_proposal_example(client):
    r = client.post("/api/v1/bayes-calculations", json={"p_f_given_a": 0.7, "p_f_given_not_a": 0.3, "prior_a": 0.5})
    assert r.status_code == 200 and r.get_json()["posterior"] == pytest.approx(0.7)


# ---------------------------------------------------------------- validation errors (RFC 9457)
def test_missing_text_field(client):
    body = _assert_problem(_post(client, {}), 422, "/validation-error")
    assert body["errors"][0]["field"] == "text"


@pytest.mark.parametrize("bad", [123, None, ["a"], {"$gt": ""}, True])
def test_text_must_be_a_string_so_operator_payloads_are_rejected(client, bad):
    _assert_problem(_post(client, {"text": bad}), 422, "/validation-error")


def test_text_too_short(client):
    body = _assert_problem(_post(client, {"text": "Far too short."}), 422, "/text-too-short")
    assert body["word_count"] == 3 and body["min_words"] == 20


def test_text_too_long(client):
    _assert_problem(_post(client, {"text": "word " * 30_000}), 422, "/text-too-long")  # 150,000 characters


@pytest.mark.parametrize("bad", ["0.5", 0, 1, -0.2, 1.5, None])
def test_prior_must_be_a_number_strictly_between_0_and_1(client, ai_like_text, bad):
    body = _assert_problem(_post(client, {"text": ai_like_text, "prior_ai": bad}), 422, "/validation-error")
    assert body["errors"][0]["field"] == "prior_ai"


def test_malformed_json(client):
    r = client.post("/api/v1/analyses", data="{oops", content_type="application/json")
    _assert_problem(r, 400, "/malformed-request")


def test_wrong_content_type(client):
    r = client.post("/api/v1/analyses", data="text=hello", content_type="application/x-www-form-urlencoded")
    _assert_problem(r, 415, "/unsupported-media-type")


def test_oversized_body_is_refused(client):
    r = client.post("/api/v1/analyses", data='{"text": "' + "a" * 500_000 + '"}', content_type="application/json")
    _assert_problem(r, 413, "/payload-too-large")


def test_bayes_probabilities_are_validated(client):
    r = client.post("/api/v1/bayes-calculations", json={"p_f_given_a": 2, "p_f_given_not_a": 0.3, "prior_a": 0.5})
    body = _assert_problem(r, 422, "/validation-error")
    assert body["errors"][0]["field"] == "p_f_given_a"


def test_bayes_impossible_event_is_a_422(client):
    r = client.post("/api/v1/bayes-calculations", json={"p_f_given_a": 0, "p_f_given_not_a": 0, "prior_a": 0.5})
    _assert_problem(r, 422, "/validation-error")


def test_unknown_route_and_wrong_method_use_problem_json(client):
    _assert_problem(client.get("/api/v1/nope"), 404, "/not-found")
    _assert_problem(client.get("/api/v1/analyses"), 405, "/method-not-allowed")


# ---------------------------------------------------------------- failure handling
def test_missing_model_degrades_gracefully(tmp_path, ai_like_text):
    app = create_app(Settings(model_path=tmp_path / "none.json"))
    c = app.test_client()
    assert c.get("/api/v1/health").get_json() == {"status": "ok", "model_loaded": False}
    _assert_problem(_post(c, {"text": ai_like_text}), 503, "/model-unavailable")
    _assert_problem(c.get("/api/v1/model"), 503, "/model-unavailable")


def test_unexpected_errors_do_not_leak_internals(model_file, ai_like_text, monkeypatch):
    app = create_app(Settings(model_path=model_file, rate_limit_per_minute=1000))
    monkeypatch.setattr("app.services.analyzer.Analyzer.analyze", lambda *a, **k: 1 / 0)
    body = _assert_problem(app.test_client().post("/api/v1/analyses", json={"text": ai_like_text}), 500, "/internal-error")
    assert "ZeroDivision" not in str(body) and "Traceback" not in str(body)


# ---------------------------------------------------------------- security controls
def test_security_headers_are_set(client):
    r = client.get("/api/v1/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"
    assert r.headers["Referrer-Policy"] == "no-referrer"
    assert "default-src 'none'" in r.headers["Content-Security-Policy"]
    assert r.headers["Cache-Control"] == "no-store"


def test_cors_allows_only_listed_origins(client):
    ok = client.get("/api/v1/health", headers={"Origin": "http://localhost:5173"})
    bad = client.get("/api/v1/health", headers={"Origin": "http://evil.example"})
    assert ok.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    assert "Access-Control-Allow-Origin" not in bad.headers


def test_rate_limit_returns_429_with_retry_after(model_file):
    app = create_app(Settings(model_path=model_file, rate_limit_per_minute=3))
    c = app.test_client()
    codes = [c.get("/api/v1/health").status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    r = c.get("/api/v1/health")
    _assert_problem(r, 429, "/rate-limited")
    assert int(r.headers["Retry-After"]) >= 1


def test_xss_payload_in_text_is_never_reflected(client):
    payload = "<script>alert(1)</script> " + "plain words here " * 12
    r = _post(client, {"text": payload})
    assert r.status_code == 200 and b"<script>" not in r.data


# ---------------------------------------------------------------- the model report and the simulations (Labs)
def test_model_report_leaves_out_bulky_internals(client):
    body = client.get("/api/v1/model").get_json()
    assert "word_model" not in body and "reference_samples" not in body and "word_evidence" not in body
    assert {"calibration", "model_comparison", "distribution_fits", "importance"} <= body.keys()


def test_analysis_response_has_passage_offsets_and_reliability(client, ai_like_text):
    body = _post(client, {"text": ai_like_text}).get_json()
    assert body["passages"] and "reliability" in body and "calibrated_log_odds" in body["explanation"]
    assert "baseline_log_odds" in body["explanation"] and "evidence" in body["passages"][0] and "words" in body


def test_power_simulation(client):
    r = client.post("/api/v1/simulations/power", json={"effect_size": 0.5, "n_per_group": 50, "trials": 400, "seed": 3})
    body = r.get_json()
    assert r.status_code == 200 and 0 <= body["empirical_power"] <= 1 and body["analytic_power"] == pytest.approx(0.70, abs=0.05)
    assert r.get_json() == client.post("/api/v1/simulations/power", json={"effect_size": 0.5, "n_per_group": 50, "trials": 400, "seed": 3}).get_json()


@pytest.mark.parametrize("bad", [{"effect_size": 9}, {"effect_size": "big"}, {"n_per_group": 1}, {"n_per_group": 99999}, {"trials": 10**6}, {"alpha": 0.9}])
def test_power_simulation_validates_inputs(client, bad):
    payload = {"effect_size": 0.5, "n_per_group": 50, "trials": 200, **bad}
    _assert_problem(client.post("/api/v1/simulations/power", json=payload), 422, "/validation-error")


def test_sampling_distribution_uses_real_reference_values(client):
    r = client.post("/api/v1/simulations/sampling-distributions", json={"feature": "avg_sentence_length", "group": "human", "n": 30, "trials": 400, "seed": 1})
    body = r.get_json()
    assert r.status_code == 200 and sum(body["histogram"]["counts"]) == 400
    assert body["sd_of_means"] == pytest.approx(body["theoretical_se"], rel=0.25)


@pytest.mark.parametrize("bad", [{"feature": "nope"}, {"group": "robots"}, {"n": 0}, {"n": "ten"}, {"trials": 10**6}])
def test_sampling_distribution_validates_inputs(client, bad):
    payload = {"feature": "avg_sentence_length", "group": "ai", "n": 20, "trials": 100, **bad}
    _assert_problem(client.post("/api/v1/simulations/sampling-distributions", json=payload), 422, "/validation-error")


def test_simulations_need_no_text_but_sampling_needs_the_model(tmp_path):
    c = create_app(Settings(model_path=tmp_path / "none.json")).test_client()
    assert c.post("/api/v1/simulations/power", json={"effect_size": 0.5, "n_per_group": 20, "trials": 100}).status_code == 200
    _assert_problem(c.post("/api/v1/simulations/sampling-distributions", json={"feature": "avg_sentence_length", "group": "ai", "n": 5, "trials": 50}), 503, "/model-unavailable")


# ---------------------------------------------------------------- file upload (PDF and Word)
LONG = "The quick brown fox jumps over the lazy dog near the quiet river bank today. " * 6


def _upload(client, data: bytes, name="file.bin", field="file", mimetype="application/octet-stream"):
    import io

    return client.post("/api/v1/extractions", data={field: (io.BytesIO(data), name, mimetype)}, content_type="multipart/form-data")


def test_a_word_file_is_turned_into_text(client, make_docx):
    r = _upload(client, make_docx([LONG, "A second paragraph of the document."]), "essay.docx")
    body = r.get_json()
    assert r.status_code == 200 and body["kind"] == "docx" and body["pages"] is None
    assert "quick brown fox" in body["text"] and body["word_count"] > 50 and body["character_count"] == len(body["text"])


def test_a_pdf_is_turned_into_text_and_can_then_be_analysed(client, make_pdf):
    r = _upload(client, make_pdf([LONG, LONG]), "report.pdf", mimetype="application/pdf")
    body = r.get_json()
    assert r.status_code == 200 and body["kind"] == "pdf" and body["pages"] == 2
    assert _post(client, {"text": body["text"]}).status_code == 200


def test_the_declared_type_and_filename_are_ignored(client, make_docx):
    assert _upload(client, make_docx([LONG]), "totally-a-picture.png", mimetype="image/png").status_code == 200


def test_unsupported_content_is_a_415(client):
    _assert_problem(_upload(client, b"plain text pretending to be a pdf", "x.pdf", mimetype="application/pdf"), 415, "/unsupported-media-type")


def test_a_damaged_document_is_a_422(client):
    _assert_problem(_upload(client, b"%PDF-1.4\nnot really", "x.pdf"), 422, "/unreadable-document")


def test_a_scanned_pdf_explains_itself(client, make_pdf):
    body = _assert_problem(_upload(client, make_pdf([""]), "scan.pdf"), 422, "/unreadable-document")
    assert "scanned" in body["detail"]


def test_a_request_without_a_file_is_a_validation_error(client):
    body = _assert_problem(_upload(client, b"x", field="document"), 422, "/validation-error")
    assert body["errors"][0]["field"] == "file"


def test_a_json_body_is_not_an_upload(client):
    _assert_problem(client.post("/api/v1/extractions", json={"file": "abc"}), 415, "/unsupported-media-type")


def test_an_oversized_upload_is_refused(model_file, make_docx):
    small = create_app(Settings(model_path=model_file, max_upload_bytes=2_000, rate_limit_per_minute=0)).test_client()
    _assert_problem(_upload(small, make_docx([LONG * 40]), "big.docx"), 413, "/payload-too-large")


def test_a_document_with_too_much_text_is_refused_with_the_limit(model_file, make_docx):
    tight = create_app(Settings(model_path=model_file, max_text_chars=200, rate_limit_per_minute=0)).test_client()
    body = _assert_problem(_upload(tight, make_docx([LONG]), "long.docx"), 422, "/text-too-long")
    assert body["max_chars"] == 200


def test_json_requests_keep_their_small_limit_while_uploads_may_be_larger(client, make_docx):
    huge_json = client.post("/api/v1/analyses", data='{"text": "' + "a" * 450_000 + '"}', content_type="application/json")
    assert huge_json.status_code == 413
    assert _upload(client, make_docx([LONG * 200]), "bigger.docx").status_code == 200  # tens of KB, well over nothing
