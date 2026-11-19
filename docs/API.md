# API reference (v1)

Base path `/api/v1`. JSON in, JSON out. No authentication: the server is meant to run locally. Versioning: breaking changes would go to `/api/v2`; additive fields may appear in v1.

## Endpoints

### `GET /health`
`200` → `{"status": "ok", "model_loaded": true}`

### `GET /model`
The full statistics report the results screen draws (about 120 KB): `settings`, `split` (with `by_source`), `source` (with `cleaning`), `model` (the Naive Bayes baseline), `boosted` (the trees' settings and baseline), `calibration`, `descriptive`, `histograms`, `hypothesis_tests` (with Holm-adjusted and rank-test p-values), `effects_by_source`, `single_feature_bayes`, `distribution_fits`, `model_comparison` (Naive Bayes, full-covariance Gaussian, boosted trees), `evaluation` (`text_level`, `length_matched`, `by_source` and `unseen_source`, with ROC curves), `importance` (permutation importance), `length_confound`, `independence_check`, `features` (name, label, unit, formula, idea, family), `feature_families` and `word_table` (the everyday-word table: rate per 10,000 words in each group and the evidence of every word). The word-probability table and reference samples stay on the server.
Errors: `503 model-unavailable`.

### `POST /analyses`
Scores one text. Nothing is stored.

Request
```json
{ "text": "…at least 20 words…", "prior_ai": 0.2 }
```
`text` is required (string, at most 100,000 characters). `prior_ai` is optional (number strictly between 0 and 1); it overrides the learned base rate.

Response `200` (abridged: lists and objects are cut to their first items; the numbers are from a real run on the "ChatGPT answer" example text)
```json
{
  "word_count": 101, "sentence_count": 5,
  "features": { "avg_sentence_length": 20.667, "avg_word_length": 4.929, "capital_words": 0.0, "commas": 8.34, "…": "14 more" },
  "score": { "probability_ai": 0.9875, "percent": 98.7, "raw_probability_ai": 0.915, "interval": null,
             "verdict": "likely_ai", "verdict_label": "Likely AI-generated", "bands": { "likely_human_below": 0.35, "likely_ai_above": 0.65 } },
  "passages": [ { "start": 0, "end": 294, "word_count": 46, "probability_ai": 0.942, "log_odds": 1.519,
                  "features": { "avg_sentence_length": 23.0, "…": "17 more" },
                  "evidence": { "avg_sentence_length": -0.047, "avg_word_length": -0.112, "…": "16 more" } } ],
  "explanation": { "prior_ai": 0.51, "baseline_log_odds": 0.303, "posterior_log_odds": 2.371, "calibrated_log_odds": 4.368,
                   "calibration": { "slope": 1.86, "intercept": -0.043 }, "n_passages": 2, "probability_ai": 0.9875,
                   "contributions": [ { "feature": "word_evidence", "value": 0.067, "evidence": 1.574, "direction": "ai",
                                        "human_mean": -0.014, "ai_mean": 0.019 } ],
                   "families": [ { "key": "words", "label": "Word choice", "evidence": 1.88 } ] },
  "words": { "ai": [ { "word": "may", "count": 4, "evidence": 0.89, "share": 0.035 } ],
             "human": [ { "word": "at", "count": 3, "evidence": -0.38, "share": -0.011 } ],
             "other_share": -0.025, "vocabulary_words": 55, "total_words": 101 },
  "narrative": [ { "feature": "word_evidence", "label": "Everyday-word evidence", "direction": "ai", "text": "..." } ],
  "prior_sensitivity": [ { "prior_ai": 0.1, "probability_ai": 0.552 } ],
  "warnings": [],
  "reliability": { "length_matched": { "balanced_accuracy": 0.744, "specificity": 0.713, "recall": 0.774, "auc": 0.822, "band": [40, 60], "n": 17526 },
                   "text_level": { "accuracy": 0.875, "auc": 0.948, "n": 5153, "recall": 0.882, "specificity": 0.868 } },
  "timings_ms": { "passages": 0.1, "features": 1.1, "evidence": 94.1, "calibration": 0.8, "total": 106.5 },
  "model": { "trained_at": "2026-11-15T18:32:52+00:00", "source_name": "Kaggle abstracts + HC3 answers + LLM essays, news and stories", "train_rows": 20603 },
  "disclaimer": "This score is a statistical estimate, not proof. ..."
}
```
- **The score adds up.** `baseline_log_odds` + the sum of every `contributions[].evidence` = `posterior_log_odds` (exactly, up to floating point). The same holds for each passage: `baseline_log_odds` + the sum of `passages[].evidence` = `passages[].log_odds` (to the 4 decimals sent). `calibrated_log_odds` = `slope` x `posterior_log_odds` + `intercept`.
- `passages` carries character offsets into the submitted text, never the text itself. `interval` is `null` when the text has fewer than 3 passages. `verdict` is one of `likely_human`, `uncertain`, `likely_ai`.
- `words` names only words from the model's public table of everyday words (and only those whose evidence is at least 0.1 in size); it never echoes other text.
- `prior_ai` in the request replaces the learned base rate (here 0.51) by adding the difference in log-odds; `prior_sensitivity` shows the result under 10%, 50% and 90%.
- Warning codes: `not_english` (fewer than 60% of the words are ones the model knows; the verdict is then always `uncertain`), `short_text`, `mixed_text` (at least a quarter of the passages read as AI and a quarter as human), `outside_training_range`, `length_confound` (a measurement that tracks passage length moved this score).

### `POST /extractions`
Turns an uploaded PDF or Word file into text. `multipart/form-data` with a `file` field. The file is read in memory and never stored. The type is decided from the bytes, not the filename or declared type.

Response `200`: `{ "text": "...", "kind": "pdf" | "docx", "pages": 12 | null, "word_count": 3100, "character_count": 19800 }`. Send the returned `text` to `POST /analyses`.

Limits: 5 MB file; PDFs up to 300 pages; Word files whose decompressed size is within safe limits; at most 100,000 characters of text.

### `POST /simulations/power`
Request `{ "effect_size": 0.5, "n_per_group": 30, "alpha": 0.05, "trials": 1000, "seed": 1 }` (`alpha`, `trials`, `seed` optional; effect size 0 to 3, n 2 to 500, trials 10 to 5000).
Response: `empirical_power` (share of simulated Welch t-tests that were significant), `analytic_power` (noncentral t), `p_value_histogram` `{edges, counts}`.

### `POST /simulations/sampling-distributions`
Request `{ "feature": "avg_sentence_length", "group": "human", "n": 25, "trials": 1500, "seed": 7 }`. Draws samples of size `n` from real reference values stored with the model.
Response: `sd_of_means`, `theoretical_se` (sigma / sqrt(n)), `skewness_of_values`, `skewness_of_means`, `histogram`, `values_histogram`. Needs the model (`503` otherwise).

### `POST /bayes-calculations`
Request `{ "p_f_given_a": 0.7, "p_f_given_not_a": 0.3, "prior_a": 0.5 }` (each between 0 and 1).
Response `200` `{ "p_f_given_a", "p_f_given_not_a", "prior_a", "p_f": 0.5, "posterior": 0.7 }`.

## Errors

All errors are `application/problem+json` (RFC 9457): `type`, `title`, `status`, `detail`, `instance`, plus extension fields. `type` is `https://ai-text-analyzer.local/errors/<slug>`.

| Status | Slug | When | Extra fields |
|---|---|---|---|
| 400 | `malformed-request` | body is not valid JSON | |
| 404 | `not-found` | unknown path | |
| 405 | `method-not-allowed` | wrong HTTP method | |
| 413 | `payload-too-large` | JSON body over 400 KB, or an upload over 5 MB | |
| 415 | `unsupported-media-type` | not `application/json` (or `multipart/form-data` for uploads); or a file that is not a PDF or `.docx` | |
| 422 | `unreadable-document` | damaged, password-protected, scanned (no text), too many pages, or too large when decompressed | |
| 422 | `validation-error` | wrong type or range; also impossible Bayes inputs (P(F) = 0) | `errors: [{field, message}]` |
| 422 | `text-too-short` | fewer than the model's minimum words (20) | `word_count`, `min_words` |
| 422 | `text-too-long` | over 100,000 characters (pasted or extracted) | `length`, `max_chars` |
| 429 | `rate-limited` | over the per-client limit (default 300 per minute) | `retry_after`, header `Retry-After` |
| 500 | `internal-error` | unexpected failure (details only in the server log) | |
| 503 | `model-unavailable` | no valid `model.json` with its `model.joblib` next to it is loaded | |

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `AITA_MODEL_PATH` | `backend/models/model.json` | model file to load (its `.joblib` twin is loaded from the same folder) |
| `AITA_CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | allowed browser origins |
| `AITA_RATE_LIMIT_PER_MINUTE` | `300` | per client address; `0` disables |
| `AITA_MAX_TEXT_CHARS` | `100000` | longest accepted text |
| `AITA_MAX_CONTENT_LENGTH` | `400000` | largest JSON request body in bytes |
| `AITA_MAX_UPLOAD_BYTES` | `5000000` | largest uploaded PDF or Word file |
| `AITA_FRONTEND_DIST` | `frontend/dist` | built React app to serve |
| `PORT` | `5000` | port for `run.py` |
