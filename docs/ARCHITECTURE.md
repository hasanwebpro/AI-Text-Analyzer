# Architecture

## Requirements in one table

| Kind | Requirement |
|---|---|
| Functional | Score pasted text or an uploaded PDF/Word file 0 to 100% with an explanation and per-passage highlights; show the statistics behind the method; retrain from the public datasets |
| Explainability | Every number traceable to a formula from the course; a per-text and per-passage breakdown of how the score was built |
| Non-functional | Runs on one student laptop; answers in about a second for a long document; no accounts, no stored text; repeatable training; honest about limits |
| Out of scope | User accounts, history, a database, deep-learning detectors |

## Overview

```mermaid
graph TD
    DATA["Kaggle abstracts CSV + HC3 answers<br/>+ llm-generated-texts (read-only)"] --> TRAIN["scripts/train.py<br/>clean, split 80/20, measure, fit, evaluate"]
    TRAIN --> MODEL[("models/model.json<br/>every statistic shown in the app")]
    TRAIN --> TREES[("models/model.joblib<br/>the boosted trees")]
    MODEL --> STORE["ModelStore<br/>load + validate"]
    TREES --> STORE
    UPLOAD["PDF / Word upload"] --> EXTRACT["extraction<br/>in memory, with limits"]
    EXTRACT --> API
    STORE --> ANALYZER["Analyzer<br/>score + explain one text"]
    ANALYZER --> API["Flask API /api/v1"]
    STORE --> API
    API --> UI["React app, one page<br/>input, processing, results"]
    NB["Notebook<br/>(same code, step by step)"] -.reproduces.-> MODEL
```

## Layers (dependencies point downwards only)

1. **Pure statistics** (`app/features/`, `app/analysis/`, `app/classifiers/`, `app/evaluation/`): functions and small classes with no web code and no knowledge of how data is loaded. Every statistic is tested against a hand calculation or SciPy.
2. **Data and training** (`app/preprocessing/`, `app/training/`): reads and cleans the datasets, runs the lifecycle steps in order, writes the model files.
3. **Prediction and application logic** (`app/inference/`, `app/services/`): scores one text, decides the verdict and warnings, loads the model files, reads PDF and Word uploads.
4. **`app/api/`**: HTTP only: validation, errors, security headers. No statistics here.
5. **`frontend/`**: one page with three screens (input, processing, results) driven by a small state machine (`useAnalysisFlow`). Presentation only. It shows numbers computed by the backend and does not re-implement the model. The only client-side arithmetic is drawing helpers (scales, ranking, folding small bars into one).

`app/model_files.py` is the one agreement between training (which writes the model) and the services (which read it): the schema version and where the trees are saved. The folder-by-folder map is [backend/app/README.md](../backend/app/README.md) and [frontend/src/README.md](../frontend/src/README.md); where each design principle (SOLID) is applied is in [PPT-GUIDE.md](PPT-GUIDE.md).

## Decisions

### ADR-1: score with boosted trees; keep Naive Bayes as the baseline and the teaching model
- **Context:** the proposal names Naive Bayes. It reached 84% on the Kaggle abstracts alone, but once the corpus held nine kinds of writing it falls to 65.6% (cross-validated AUC 0.80): one bell curve per group cannot describe a mixture of kinds of writing, and chapter 4 of the app shows measurements whose gap *flips sign* between kinds (in abstracts AI sentences are much shorter than human ones; in finance answers they are longer). An earlier experiment on cached features, on the six kinds of writing then in the corpus: Naive Bayes 64%, logistic regression 69%, full-covariance Gaussian 70%, an additive model (each measurement its own curve) 79%, boosted trees of depth 3 about 87%, unrestricted trees 89%. With the final 18 measurements on all nine kinds the cross-validated figures are Naive Bayes 65.6%, full-covariance Gaussian 72.1%, boosted trees 87.7%.
- **Decision:** deploy gradient-boosted trees (300 trees, depth 5, scikit-learn `HistGradientBoostingClassifier`). The depth was chosen on the nine kinds of writing: depth 5 beat depth 3 by 2.8 points of accuracy (87.4% against 84.6%, AUC 0.948 against 0.926) and lifted every kind, while 600 trees at half the learning rate added nothing (87.3%) and accuracy on kinds never studied did not move. Keep Naive Bayes, written from first principles, as the documented baseline, as the model behind the Bayes' theorem chapter, and as the comparison on every metric.
- **Alternatives:** a neural network (opaque and unjustified at this size); a deeper or larger tree ensemble (no gain beyond depth 5 in the comparison above); staying with Naive Bayes (explainable but wrong for this data).
- **Trade-offs:** the score is no longer a simple sum, so ADR-2 is needed to explain it. A teacher can still follow every step: measurements, then a model, then calibration.

### ADR-2: explain the trees with Shapley values
- **Problem:** a tree ensemble's score has no "one term per feature" form.
- **Decision:** a measurement's evidence is its average marginal effect on the score when the measurements are switched from "a typical passage" (the median of each) to this passage's values one at a time, in random orders (each order also tried reversed). Every passage is explained, and the text's explanation is the average over its passages.
- **Property that matters:** along any order the steps form a path from the baseline score to the passage's score, so the evidence **always sums exactly** to `score - baseline`, whatever the number of orders sampled. Fewer orders make one passage's split noisier, never wrong. Long documents use fewer orders per passage so the total work stays bounded (64 feature orders per passage for up to 40 passages, falling to 16 for long documents).
- **Trade-off:** about 100 ms for a 100-word text and 0.9 s for a 15,000-word document; sampled orders make the split of one passage slightly noisy, which is why the arithmetic drawer reports it to three decimals only.

### ADR-3: several kinds of writing and generations of models, with accuracy reported for each
- **Context:** with the abstracts alone, an ordinary ChatGPT answer was judged "can't tell". A model knows only the population it was sampled from. Adding HC3 (ChatGPT from late 2022) fixed answers but not essays, news or stories, and not newer models.
- **Decision:** three sources. HC3 (Human ChatGPT Comparison Corpus, CC BY-SA 4.0): one human and one ChatGPT answer per question, five topics, with its pre-tokenised human answers repaired (`do n't`, `word .`). `llm-generated-texts` (artnitolog on Hugging Face): student essays, Reuters news articles and r/WritingPrompts stories written by people, with the same prompts answered by GPT-4 Turbo, GPT-4o, Claude 3 Opus, Llama 3 70B and Command R+ (one human and one AI text per prompt, the model chosen at random, so every model is represented and the classes stay balanced). Every text keeps a `source` label, the split is stratified by source and author, and accuracy is reported **per kind of writing**.
- **Left out on purpose:** the dataset's YandexGPT 3 Pro and GigaChat Pro columns: 5% to 13% of their answers are refusals, very short or not in English, and a third of GigaChat's are exact duplicates.
- **Extra honesty check:** for each kind, learn everything (word tables and model) from the *other* kinds only and score that kind's test texts. That is the best preview of what happens to a pasted text that resembles nothing in the study set, and it is shown in the app (chapter 7) and in the notebook (stage 14).
- **Licence:** `llm-generated-texts` states none. It is read from `backend/data/raw/`, which is not part of the repository, and the project redistributes none of its texts; the README says so and shows how to download it.
- **Trade-offs:** all the AI texts are answers to prompts from a handful of systems at particular times; newer models write differently (stated as a limit).

### ADR-4: everyday-word evidence, cross-fitted
- **Decision:** one measurement is Bayes on words. For a vocabulary of everyday words found in at least 2% of the texts of *every* kind of writing (topic words are excluded, so a text cannot be recognised by its subject), `evidence(w) = ln P(w | AI) - ln P(w | human)` with add-one smoothing and one pooled slot for any other word; a passage's value is the average over its words (the Mosteller and Wallace 1964 method).
- **Leakage control:** while learning, each study text is measured with a table counted *without* the texts of its own cross-validation fold. Otherwise the table would already know the text's label and the measurement would look better than it is. The final table, counted on all study texts, is what scores new text.
- **Trade-off:** more code in the pipeline (`learn_tables`, `measure`), in exchange for a trustworthy estimate.

### ADR-5: equal weight for every kind of writing and author
- **Decision:** when the trees are fitted, every passage of a text shares one unit of weight, and every cell (kind of writing x human/AI) gets the same total weight, so the biggest dataset cannot dominate what is learned and a small group is not ignored (post-stratification).
- **Evidence:** in an experiment it lifted general questions from 76% to 84% balanced accuracy at a cost of about 2 points on abstracts, with the overall accuracy unchanged (0.896 to 0.899).

### ADR-6: score passages, not whole texts (controlling a confounder)
- **Context:** human abstracts average about 285 words and AI abstracts 47; "unique / total words" falls with length (r = -0.89). The first version scored whole texts and its 98% accuracy was mostly length.
- **Decision:** cut texts into passages of about 40 words (whole sentences, aware of paragraphs, bullets and wrapped PDF lines); measure vocabulary variety in 20-word stretches (MATTR); score a text as the **mean** of its passages' log-odds; evaluate both on whole texts and on equal-length passages.
- **Trade-offs:** lower but honest accuracy; the equal-length evaluation set is clustered by text, so its intervals are slightly optimistic.

### ADR-7: Platt calibration on whole-text, cross-validated scores
- **Context:** a first attempt calibrated on single-passage scores and made test log-loss worse, because the app scores whole texts.
- **Decision:** fit `slope x log-odds + intercept` by maximum likelihood on 5-fold out-of-fold whole-text scores of the boosted model.

### ADR-8: the model is a JSON report plus a joblib file
- **Decision:** `models/model.json` holds every statistic the UI displays and the word tables (human-readable, safe to load, versioned with `schema_version`). `models/model.joblib` holds the trees, which have no readable form.
- **Security:** a joblib file is a Python pickle and can run code when loaded. It is only ever read from the project's own `models/` folder next to the JSON that names it; never load one from somewhere you do not trust. A missing or damaged file is reported as `model-unavailable` with the fix.
- **Trade-off:** two files must travel together; the store checks for both.

### ADR-9: leave em dashes out of every measurement
- **Context:** in the 2022 texts people used em dashes more than ChatGPT did, so a model learns "em dash means human". Newer AI models are known for using them heavily, so that rule now points the wrong way.
- **Decision:** the punctuation measurements count commas, semicolons and typed hyphens, but never em or en dashes. The same reasoning is behind keeping measurements that point the same way in every kind of writing (figures, acronyms, sentences that open with a conjunction).

### ADR-10: modular monolith, Flask serves the built React app
- **Decision:** one process, one command (`run.bat`). In development Vite proxies `/api` to Flask.
- **Alternatives:** separate services and containers (unjustified at this scale).
- **Trade-off:** Flask's development server is not for public exposure; the README says so.

### ADR-11: hand-drawn SVG charts, no chart library
- **Why:** the charts are the explanation (the Evidence Ledger, overlaid distributions, box plots, the per-kind effect grid), so they need exact control, and it keeps the dependency count and bundle small.

### ADR-12: file upload is decided by content, bounded, and in memory
- **Threats:** a file with a lying extension, zip bombs, huge or encrypted PDFs, parser crashes.
- **Decisions:** type from magic bytes (`%PDF-`, or a zip containing `word/document.xml`); 5 MB limit enforced per route; page and decompressed-size limits checked before parsing; parser errors become clear 422 messages; nothing is written to disk or logged. JSON routes keep a small 400 KB limit.
- **Residual risk:** `pypdf` and `python-docx` run in the server process; keep the server local or isolate it before exposing it.

### ADR-13: one page, three screens, no router
- **Decision:** input, processing and results are screens of a single page swapped by a state machine, so the user never chooses between tabs. The processing screen shows the real server timings, and the results screen shows the verdict and highlights first, with the evidence, statistics and accuracy folded behind one button. The result can be printed as a report (`window.print()` with a print stylesheet), so no PDF library is needed.

### ADR-14: remove formatting clues that say nothing about the writing
- **Problem:** datasets are built differently for their two classes. In `llm-generated-texts` the human texts separate paragraphs with one newline and the AI texts with a blank line; 54% of the AI news articles contain `**bold**` words and 60% start with a title, against none of the human ones. In HC3 the human answers were pre-tokenised. A model can score well by reading such clues instead of the writing, which is accuracy that disappears on real text.
- **Decision:** clean every dataset at load time: repair HC3's tokenisation; strip markdown emphasis and heading marks, drop a markdown title on the first line, and give every paragraph break the same form in `llm-generated-texts`. Plain first lines are kept, because a person may have written them. The measurements themselves ignore markup (asterisks are not counted) and typographic quotes (curly and straight are treated alike).
- **Trade-off:** a plain-text headline on the AI news articles (21% of them) remains; it is a small, honest residue and is mentioned in the limits.

## Failure modes

| Failure | Behaviour |
|---|---|
| `model.json` or `model.joblib` missing, corrupt or wrong version | Server still starts; `/health` reports `model_loaded: false`; analysis endpoints answer `503 model-unavailable` with the fix |
| Text too short or too long | `422` with word count and limits |
| Unreadable file (damaged, encrypted, scanned, too big) | `422` with a plain-language reason; the screen offers a way back to the text |
| Passages that disagree (part AI, part human) | `mixed_text` warning; the notes open by themselves and the page points to the individual passages |
| A measurement that never varies in a group (for example no question marks) | Handled everywhere: no NaN reaches the JSON file; its distribution fit says "never varies" |
| Server not running | The UI shows a plain message saying how to start it |
| Unexpected exception | Logged on the server; client gets a generic `500` with no internals |

## Security summary

Strict JSON type validation (operator objects such as `{"$gt": ""}` are rejected), request size and character limits, rate limiting, CORS allow-list, `nosniff` / frame / referrer / CSP headers, no stored or logged user text, no secrets in the code (configuration comes from `AITA_*` environment variables), server bound to localhost. Downloaded datasets are treated as data only: read, never executed. The trees are loaded with joblib only from the project's own `models/` folder.
