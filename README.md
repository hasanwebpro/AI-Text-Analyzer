# AI Text Analyzer

A one-page web app that reads a text (pasted, or from a **PDF or Word file**) and gives an **AI-likelihood score from 0% to 100%**, built from probability and statistics so that every number can be explained, down to the single passage and the single word.
Project for *Probability and Statistics* ("A Human-vs-AI Writing Score Generator Using Probability and Statistics").

**The flow is one page, three screens that swap in place:**

1. **Input.** Paste text, drop or upload a `.pdf` / `.docx` file, or try one of two example texts.
2. **Processing.** A progress ring walks through the real stages (cut into passages, measure 18 things, compare, weigh the evidence, calibrate). The finished card shows the time each stage really took on the server.
3. **Results.** One dashboard:
   - the verdict, the chance of AI and its range, and **what moved the score** (sentence shape, word choice, specifics, voice, punctuation);
   - **your own text highlighted** passage by passage; select a passage to see the evidence behind *its* score;
   - **Show the math behind this score** opens the **Evidence Ledger** (the score built like a bank balance), the **everyday words** that leaned each way, where your text sits on each measurement, and the full statistics (data, tests, Bayes' theorem, model comparison, accuracy per kind of writing, limits);
   - **Save report as PDF** (the browser's print dialog, with a print layout).

**For presenting:** follow the eight-minute [docs/DEMO-SCRIPT.md](docs/DEMO-SCRIPT.md), read [docs/STATISTICS-EXPLAINED.md](docs/STATISTICS-EXPLAINED.md) (every number is real, with answers to common questions) and open the notebook [notebooks/AI_Text_Analyzer_ML_Lifecycle.ipynb](notebooks/AI_Text_Analyzer_ML_Lifecycle.ipynb) in Anaconda: one section per machine-learning lifecycle stage, each saying what is done, why, and where probability or statistics appears. It uses the same tested code as the app and checks that it reproduces the app's saved model.

## Research paper

The conference-style paper (two columns, 8 pages with references) is [docs/report/AI_Text_Analyzer_IEEE_Report.pdf](docs/report/AI_Text_Analyzer_IEEE_Report.pdf). Its results are read from the trained model, so they can be reproduced:

| Step | Command (from the project folder) | What it does |
|---|---|---|
| 1 | `backend\.venv\Scripts\python backend\scripts\train.py` | optional: retrains from the data (see below) |
| 2 | `backend\.venv\Scripts\python docs\report\make_figures.py` | redraws the paper's figures |
| 3 | `backend\.venv\Scripts\python docs\report\build_report.py` | writes the Word file; open it in Word and save as PDF |

Rebuilding overwrites anything typed into the Word file, so put team names and the repository link into `TEAM` and `REPOSITORY_URL` at the top of `build_report.py`.

## Run it (Windows)

Prerequisites: Python 3.11+ and Node.js 20+. On macOS or Linux use `.venv/bin/python` instead of `.venv\Scripts\python`, and start the app with `backend/.venv/bin/python backend/run.py`.

```bash
cd backend
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python scripts\train.py        # reads the data under backend/data/raw, writes models/model.json and model.joblib (about 10 minutes)
cd ..\frontend
npm install
npm run build
cd ..
run.bat                                       # starts everything on http://127.0.0.1:5000
```

`backend/models/model.json` and `model.joblib` are already included, so you can skip training unless you want to retrain. They must stay together: the JSON holds every statistic, the joblib file holds the trees.

**The data** (public, no login) goes under `backend/data/raw`, which is not part of the repository:

```bash
cd backend
set KAGGLEHUB_CACHE=%CD%\data\raw
.venv\Scripts\python -m pip install kagglehub
.venv\Scripts\python -c "import kagglehub; print(kagglehub.dataset_download('hasanyiitakbulut/ai-and-human-text-dataset'))"
mkdir data\raw\hc3
powershell -Command "Invoke-WebRequest https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/all.jsonl -OutFile data\raw\hc3\all.jsonl"
mkdir data\raw\llmgen
powershell -Command "Invoke-WebRequest https://huggingface.co/datasets/artnitolog/llm-generated-texts/resolve/main/data/train-00000-of-00001.parquet -OutFile data\raw\llmgen\train-00000-of-00001.parquet"
```

The first is the abstracts (CC BY 4.0). The second is HC3, about 74 MB (CC BY-SA 4.0). The third is `llm-generated-texts`, about 42 MB: student essays, news articles and short stories written by people, and the same prompts answered by GPT-4 Turbo, GPT-4o, Claude 3 Opus, Llama 3 and Command R+. **Its dataset card states no license**, so check the terms before you reuse it; this repository does not contain any of its texts. Reading it needs `pyarrow` (in `requirements-dev.txt`). `train.py --no-hc3 --no-llmgen` trains on the abstracts alone, and each file is optional.

### Development mode (hot reload)

```bash
cd backend && .venv\Scripts\python run.py        # API on :5000
cd frontend && npm run dev                       # React on :5173, proxies /api to :5000
```

### Tests

```bash
cd backend  && .venv\Scripts\python -m pytest            # statistics vs hand calculations and SciPy, the training pipeline, API contract, security, file extraction
cd frontend && npm test                                  # formatting, chart maths, the three-screen flow, every chapter rendered from the real trained model
```

## What it measures

Every text is cut into passages of about 40 words. Each passage gets **18 measurements** in five families, plus the evidence of **119 everyday words**:

| Family | Measurements |
|---|---|
| Sentence shape | sentence length, sentence rhythm (SD of sentence lengths) |
| Word choice | **everyday-word evidence** (Bayes on words), word surprise (average −log₂ P(word)), word length, vocabulary variety (unique ÷ total in fixed 20-word stretches), formal connectives |
| Specifics | figures (digits), words in capitals |
| Voice | contractions, first person, addressing the reader, questions and exclamations, lower-case sentence starts, sentences opening with And/But/So |
| Punctuation | punctuation per 100 words, commas, semicolons and typed dashes |

**Gradient-boosted decision trees** combine them (Naive Bayes, the proposal's model, is kept as the baseline and for the Bayes' theorem chapter). Each measurement's share of the score is computed with **Shapley values**, so the shares always add up exactly to the score, for every passage and for the whole text. A text's score is the average over its passages, and **Platt scaling** calibrates it so that "80%" means about 80%.

## Results and honest limits

Trained on 25,756 texts from nine kinds of writing (academic abstracts; ChatGPT-vs-people answers on finance, medicine, general questions, a computer-science wiki and Reddit; student essays, news articles and short stories with texts from GPT-4 Turbo, GPT-4o, Claude 3 Opus, Llama 3 and Command R+), and tested on 5,153 texts that were set aside before anything was learned:

| Evaluation | Result |
|---|---|
| All test texts | accuracy **87.5%**, AUC 0.948 (95% interval 0.942 to 0.954): AI caught 88.2%, human texts cleared 86.8% |
| Equal-length passages (40–60 words, 17,526 passages) | balanced accuracy **74.4%**, AUC 0.822 |
| Each kind of writing (balanced accuracy) | 70.5% (student essays) to 97.2% (medical questions) |
| A kind of writing the model **never studied** (balanced accuracy) | **68.4%** on average over the nine kinds (85.9% when each was studied); 48.1% for abstracts, a coin toss |
| Calibration | expected calibration error 0.011 |

What to take from it: the tool works well on writing like the study texts and loses much of its accuracy on writing that is unlike them (emails, chat messages and social posts were not studied, and AI text from later models or edited by a person is likely to be missed). About 1 human text in 8 is wrongly flagged, and formal human writing such as student essays and encyclopedia prose is flagged most often. Adding essays, news and stories from newer models helped with modern AI text but lowered the headline accuracy, because those kinds are harder: the honest number is the lower one. In an informal check with 8 short texts that an AI assistant wrote in everyday formats, the average chance of AI rose from 41% to 60%: 2 are now clearly caught, 5 sit in "can't tell" and a first-person email is still called human. The first version reported over 98%, but most of that was a **length confound** (human abstracts average 285 words, AI abstracts 47); controlling for length and widening the data gave the honest figures above. The score is an estimate, never proof, and must not be used alone to accuse anyone. Details in [docs/STATISTICS-EXPLAINED.md](docs/STATISTICS-EXPLAINED.md).

## Project layout

The backend folders follow the machine-learning lifecycle, so you can read them in order. For presenting the code and the course concepts, see [docs/PPT-GUIDE.md](docs/PPT-GUIDE.md).

```
backend/
  app/
    preprocessing/   1. data: read the three datasets and clean them
    features/        2. features: text -> passages -> 18 measurements (catalog.py lists them all)
    analysis/        3. statistics: describe, Welch test, effect size, Holm, Bayes, distribution fits, simulations
    classifiers/     4. models: Naive Bayes, full-covariance Gaussian, boosted trees + Shapley values
    evaluation/      5. evaluation: confusion matrix, ROC/AUC, calibration
    training/        runs steps 1 to 5 in order and saves the model
    inference/       6. prediction: score one new text and explain it
    services/        analyze a text, read PDF/Word files, load the model
    api/             Flask routes, request validation, RFC 9457 errors, security middleware
  scripts/train.py   command-line training
  models/            model.json (every statistic the app shows, human-readable) + model.joblib (the trees)
  tests/
frontend/            React 18 + Vite, Material Design, hand-drawn SVG charts (one page); code map in frontend/src/README.md
notebooks/           the ML-lifecycle notebook (runs in Anaconda)
docs/                PPT-GUIDE.md, STATISTICS-EXPLAINED.md and DEMO-SCRIPT.md (the last two generated from the model by
                     generate_explainer.py), ARCHITECTURE.md (with the decisions), API.md
docs/report/         the IEEE-style research report (.docx and .pdf); rebuild with make_figures.py, then build_report.py
```

## Security and privacy notes

- Text and uploaded files are processed in memory, never stored or logged (only sizes and the resulting probability are logged).
- The downloaded datasets are treated as untrusted data: they are only ever read, never executed, and live under `backend/data/raw/`, which is git-ignored.
- **Uploads:** PDF and `.docx` only, decided from the file's bytes (not its name or declared type); 5 MB limit; PDFs over 300 pages, encrypted PDFs, scanned (image-only) PDFs, damaged files and Word files that expand to a huge size (zip bombs) are refused with clear messages. Legacy `.doc` is not supported (save as `.docx`). The PDF/Word parsers run inside the server process, so keep the server local.
- Strict type validation, request limits (JSON 400 KB, text 100,000 characters), per-client rate limiting, CORS allow-list, security headers and a Content-Security-Policy.
- `models/model.joblib` is a Python pickle: it is loaded only from the project's own `models/` folder. Never replace it with a file from a source you do not trust.
- The server binds to `127.0.0.1` only. `run.py` uses Flask's development server, fine for a local demo; put a production WSGI server (for example `waitress`) in front before exposing it to others.

## Credits

Data: hasanyiitakbulut, [*AI and Human Text Dataset*](https://www.kaggle.com/datasets/hasanyiitakbulut/ai-and-human-text-dataset), Kaggle (CC BY 4.0); Guo et al., [*HC3: Human ChatGPT Comparison Corpus*](https://huggingface.co/datasets/Hello-SimpleAI/HC3), 2023 (CC BY-SA 4.0), which also supplies the two example texts (held-out test texts); artnitolog, [*llm-generated-texts*](https://huggingface.co/datasets/artnitolog/llm-generated-texts), Hugging Face (no license stated; its human texts come from IvyPanda essays, the Reuters 50-50 corpus and r/WritingPrompts, and its prompts follow Verma et al.'s *Ghostbuster* and MGTBench). Method: Mosteller and Wallace (1964) for Bayes on everyday words; Shapley (1953) for the fair split of a score. Colour palette and Roboto type style are taken from the FYP prototype; the processing screen follows the feel of its analysis-progress screen.
