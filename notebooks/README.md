# Notebook

`AI_Text_Analyzer_ML_Lifecycle.ipynb` walks through the 16 stages of a machine-learning project on the real data (the Kaggle abstracts and the HC3 answers). Each stage says **what** is done, **why**, and marks the probability and statistics behind it (📊). It uses the same tested Python code as the web app (`backend/app`), so its numbers are the app's numbers.

## Run it in Anaconda

1. Open **Anaconda Navigator → JupyterLab** (or run `jupyter lab` in an Anaconda Prompt) and open `AI_Text_Analyzer_ML_Lifecycle.ipynb`.
2. Choose **Run → Run All Cells**.

It needs `numpy`, `pandas`, `scipy`, `matplotlib` and `scikit-learn` (all included with Anaconda) plus `joblib` and the project's own `backend/app` folder, which it finds by itself. The data must be in `backend/data/raw` (see the main README).

* **Full run:** about 11 minutes. Stage 15 compares the notebook's model with the app's `backend/models/model.json`; with the same data and seed, the two agree.
* **Quick run (a few minutes):** set `QUICK = True` in the first code cell. It uses a smaller sample, so its numbers differ from the app's and the reproduction check is skipped.

The notebook already contains its outputs, so you can read it without running anything.

## Rebuilding it

`build_notebook.py` writes the notebook from its source text, and `--execute` also runs every cell so the saved outputs are fresh. Re-run it after every retraining:

```bash
backend\.venv\Scripts\python notebooks\build_notebook.py --execute
```
