# Backend code map

Read the folders in the order of the machine-learning lifecycle. Each one has one job.

```
app/
├── preprocessing/   1. Data          collect the three datasets and clean them
├── features/        2. Features      text -> passages -> 18 numbers (catalog.py lists all of them)
├── analysis/        3. Statistics    describe, test (Welch), effect size, Bayes, distributions, sampling
├── classifiers/     4. Models        Naive Bayes, full Gaussian, boosted trees (one shared interface: base.py)
├── evaluation/      5. Evaluation    confusion matrix, ROC/AUC, calibration
├── training/        1-6 in order     pipeline.py runs every step and saves the model
├── inference/       6. Prediction    score one new text and explain it
├── services/        App logic        analyze a text, read PDF/Word files, load the model
├── api/             Web layer        Flask routes (no statistics here)
├── model_files.py   the format of the saved model, shared by training and services
└── config.py        settings from environment variables
```

## How a new text is scored

`api/routes.py` → `services/analyzer.py` → `inference/scoring.py` → `features/` → `classifiers/boosted_trees.py`
→ `evaluation/calibration.py` → back to the page with a verdict, warnings and an explanation.

## How the model is trained

`scripts/train.py` → `training/runner.py` → `preprocessing/corpus.py` → `training/pipeline.py`
(split → features → analysis → model selection → final fit and calibration → held-out evaluation)
→ `models/model.json` + `models/model.joblib`.

## Finding examples for a presentation

Slide-by-slide notes with real numbers are in [docs/PPT-GUIDE.md](../../docs/PPT-GUIDE.md). Every function and class
also has a short docstring. Search the code for these tags:

| Search for | You find |
|---|---|
| `ML STEP` | which lifecycle step a file belongs to |
| `STATS` | where a probability or statistics idea is used |
| `SOLID` | where a design principle is applied, and why |
| `SECURITY` | input checks and safe handling of uploads |
