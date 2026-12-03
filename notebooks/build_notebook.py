r"""Build notebooks/AI_Text_Analyzer_ML_Lifecycle.ipynb: every stage of the ML lifecycle, with the statistics behind each step.

Run it with the backend's Python (it needs nbformat and nbclient, listed in requirements-dev.txt), from any folder:

    backend\.venv\Scripts\python notebooks\build_notebook.py            # write the notebook
    backend\.venv\Scripts\python notebooks\build_notebook.py --execute  # write it and run every cell (about 11 minutes on the full corpus)

Re-run it with --execute after every retraining, so the saved outputs match the app's model (stage 15 checks that).
"""
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "notebooks" / "AI_Text_Analyzer_ML_Lifecycle.ipynb"
cells = []


def md(text):
    cells.append(new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(new_code_cell(text.strip("\n")))


# ============================================================================================ title
md(r'''
# AI Text Analyzer: the machine-learning lifecycle, step by step

**Course:** Probability and Statistics &nbsp;|&nbsp; **Question:** given a text, how likely is it that an AI wrote it, and *why*?

This notebook walks through every stage of the machine-learning lifecycle for the project. It uses the same Python code as
the web app (`backend/app`), so the numbers here are the numbers the app shows. Each stage has three parts:

* **What** we do,
* **Why** we do it,
* **The statistics** behind it (marked with 📊).

| Stage | What happens | Probability and statistics used |
|---|---|---|
| 1 | Frame the problem | Random variables, conditional probability, the two kinds of error |
| 2 | Collect the data | Populations and samples, sampling bias |
| 3 | Explore the data | Distributions, a confounding variable |
| 4 | Clean and validate | Data quality |
| 5 | Split study / test | Stratified random sampling, why the split comes first |
| 6 | Measure every passage | Estimators, add-one smoothing, cross-fitting |
| 7 | Describe the groups | Mean, median, SD, quartiles, skewness |
| 8 | Test the differences | Welch's t-test, effect size, multiple testing, a rank test |
| 9 | From evidence to probability | Bayes' theorem, likelihood ratios |
| 10 | Train and compare models | Naive Bayes, cross-validation, AIC and BIC |
| 11 | Calibrate | Logistic (Platt) scaling, reliability |
| 12 | Explain one prediction | Log-odds, Shapley values, a confidence interval |
| 13 | Evaluate on unseen texts | Confusion matrix, ROC and AUC, bootstrap intervals |
| 14 | Diagnose | Controlling a confounder, generalisation, permutation importance |
| 15 | Deploy | Reproducibility |
| 16 | Monitor and maintain | Drift, limits |

**How to run it (Anaconda).** Open *Anaconda Navigator → Jupyter Notebook*, browse to this file and choose *Kernel → Restart & Run All*.
The first cell checks that the packages and the data are there. On the full corpus the notebook takes about 11 minutes;
set `QUICK = True` in the first cell for a much shorter run on a smaller sample.
''')

code(r'''
# --- Setup: imports, paths and the settings used everywhere below -------------------------------------------------
import json, math, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sp
from scipy.special import expit            # expit(x) = 1 / (1 + e^-x): turns log-odds into a probability

warnings.filterwarnings("ignore")
BACKEND = Path.cwd().parent / "backend" if (Path.cwd().parent / "backend").exists() else Path.cwd() / "backend"
sys.path.insert(0, str(BACKEND))           # so that `import app...` finds the project's own code

QUICK = False                              # True = a smaller sample (a few minutes); False = the full corpus (about 11 minutes)
SEED = 42                                  # one seed, so every run gives the same numbers
TEST_SIZE = 0.2                            # 20% of the texts are set aside for the final test
MIN_WORDS = 20                             # a text needs at least this many words to be measured
PASSAGE_WORDS = 40                         # every text is cut into passages of about this many words
CV_FOLDS = 5                               # folds for cross-validation
PER_SOURCE_CAP = 300 if QUICK else 2000    # HC3 questions used per topic

HUMAN, AI = "#0866ff", "#7f2bd1"           # blue = human, purple = AI, everywhere in the project
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
print("Python", sys.version.split()[0], "| numpy", np.__version__, "| pandas", pd.__version__)
print("Project code folder:", BACKEND.name)
''')

# ============================================================================================ 1
md(r'''
## Stage 1. Frame the problem

**What.** For a text $t$ we want $P(\text{AI} \mid t)$: the probability that an AI wrote it, given what we can measure in it.

**Why a probability and not a yes/no.** A detector can be wrong in two ways, and the two errors do not cost the same:

| | The text is human | The text is AI |
|---|---|---|
| **We say "human"** | correct | a **miss** (false negative) |
| **We say "AI"** | a **false alarm** (false positive): a person is wrongly accused | correct |

A probability lets the reader see how sure the tool is, and lets us say "can't tell" in the middle instead of forcing a verdict.

📊 **The statistics.** The author $A \in \{\text{human}, \text{AI}\}$ is a random variable. So is every number we measure in a text
(sentence length, how often "however" appears, ...). The whole project is an exercise in **conditional probability**: we learn how the
measurements are distributed *given* the author, then turn that around to get the author *given* the measurements (Bayes' theorem, Stage 9).
''')

# ============================================================================================ 2
md(r'''
## Stage 2. Collect the data

**What.** Three public datasets with known authors:

* **Kaggle "AI and Human Text Dataset"** (the dataset in the project proposal): academic abstracts, human or AI.
* **HC3, the Human ChatGPT Comparison Corpus**: the same question answered by a person and by ChatGPT, on five topics
  (finance, medicine, general questions, computer-science wiki, casual Reddit explanations).
* **llm-generated-texts** (artnitolog, Hugging Face): student essays, news articles and short stories written by people, and the same
  prompts answered by newer models (GPT-4 Turbo, GPT-4o, Claude 3 Opus, Llama 3 70B, Command R+). One human text and one AI text per prompt,
  the AI model chosen at random. This dataset states no license, so it is used for this study only and is not redistributed with the project.

**Why three.** With the abstracts alone the first model could not judge an ordinary ChatGPT answer: it had only ever seen abstracts.
A model knows only the population it was sampled from, so each new dataset adds kinds of writing and generations of models it has never seen.

📊 **The statistics.** The texts are a **sample**; the population is "all text people and AI write". Our sample is not random from
that population: it has six kinds of writing and one AI system from one period. That is **sampling bias**, and Stage 14 measures what it costs.
''')

code(r'''
from app.preprocessing.corpus import build_corpus
from app.training.runner import find_dataset_csv, find_hc3_jsonl, find_llmgen_parquet

kaggle_csv = find_dataset_csv(BACKEND / "data" / "raw" / "datasets")
hc3_file = find_hc3_jsonl(BACKEND / "data" / "raw" / "hc3")
llmgen_file = find_llmgen_parquet(BACKEND / "data" / "raw" / "llmgen")
assert kaggle_csv or hc3_file or llmgen_file, "No data found. See README.md for where to put the three data files."
print("Kaggle file:       ", kaggle_csv.name if kaggle_csv else "not found")
print("HC3 file:          ", hc3_file.name if hc3_file else "not found")
print("llm-generated file:", llmgen_file.name if llmgen_file else "not found")

# build_corpus loads them, repairs their formatting (Stage 4), removes empty/duplicate/too-short texts and labels each text with its source
corpus, cleaning = build_corpus(kaggle_csv, hc3_file, per_source_cap=PER_SOURCE_CAP, seed=SEED, min_words=MIN_WORDS, llmgen_parquet=llmgen_file)
if QUICK:                                  # keep the quick run quick: a random 1,200 of the Kaggle abstracts
    is_kaggle = corpus["source"] == "kaggle-abstracts"
    keep = corpus[is_kaggle].sample(n=min(1200, int(is_kaggle.sum())), random_state=SEED).index
    corpus = pd.concat([corpus[~is_kaggle], corpus.loc[keep]]).reset_index(drop=True)

corpus["author"] = corpus["label"].map({0: "human", 1: "AI"})
print(f"\n{len(corpus):,} texts in total")
corpus.groupby(["source", "author"]).size().unstack()
''')

# ============================================================================================ 3
md(r'''
## Stage 3. Explore the data (EDA)

**What.** Look before modelling: how long are the texts, and does length differ between the groups?

**Why.** If one group is simply longer, a model can "detect AI" by measuring length. That would be accuracy for the wrong reason.

📊 **The statistics.** A variable that is linked to both the label and the measurements is a **confounder**. Here it is text length.
''')

code(r'''
from app.features.text_features import tokenize_words

corpus["words"] = corpus["text"].map(lambda t: len(tokenize_words(t)))
summary = corpus.groupby(["source", "author"])["words"].agg(["count", "median", "mean"]).round(0).astype(int)
display(summary)

fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
for author, colour in (("human", HUMAN), ("AI", AI)):
    axes[0].hist(corpus.loc[corpus.author == author, "words"].clip(upper=600), bins=40, alpha=0.55, color=colour, label=author)
axes[0].set(title="Words per text (all kinds together)", xlabel="words (capped at 600)", ylabel="texts"); axes[0].legend()
medians = corpus.groupby(["source", "author"])["words"].median().unstack()
medians.plot.barh(ax=axes[1], color=[AI, HUMAN], width=0.75)
axes[1].set(title="Median words per text, by kind of writing", xlabel="words", ylabel="")
plt.tight_layout(); plt.show()
print("In the abstracts, human texts are several times longer than AI texts. Length must not be allowed to decide the answer (Stage 6).")
''')

# ============================================================================================ 4
md(r'''
## Stage 4. Clean and validate

**What.** Remove empty texts, exact duplicates and texts under 20 words. Repair a formatting artefact in HC3.

**Why.** A duplicate that lands in both the study set and the test set would make the test too easy. And the datasets carry formatting
clues that have nothing to do with the writing. HC3's human answers were stored "pre-tokenised" (`do n't`, `word .`) while ChatGPT's were not.
In llm-generated-texts the human texts separate paragraphs with one newline and the AI texts with a blank line, and the AI texts often start with a
bold markdown title and use `**bold**` words (54% of the AI news articles, none of the human ones). Left alone, a model could spot that formatting
instead of the writing.

📊 **The statistics.** Rubbish in, rubbish out: every estimate below (a mean, a probability) is only as trustworthy as the sample it is computed from.
Removing an artefact that differs between the groups removes a second **confounder**.
''')

code(r'''
from app.preprocessing.corpus import clean_hc3_text, clean_llmgen_text

print("Cleaning report:", {k: v for k, v in cleaning.to_dict().items() if k not in ("class_counts", "rows_by_source")})
raw = 'i do n\'t think that \'s right . it is " fine " , really ( mostly ) .'
print("\nHC3 as stored :", raw)
print("After repair  :", clean_hc3_text(raw))
raw = "**Essay on a Company**\n\nIt is a **very** big firm.\nIt hires many people."
print("\nllm-generated as stored:", repr(raw))
print("After cleaning         :", repr(clean_llmgen_text(raw)))
''')

# ============================================================================================ 5
md(r'''
## Stage 5. Split into a study set and a test set

**What.** A random 80% of the texts is the **study set** (the model learns from it). The other 20% is the **test set**, locked away until Stage 13.

**Why first.** Everything learned later (averages, word tables, the model) must come from the study set only. If the test texts leaked into any
of it, the final accuracy would be too optimistic.

📊 **The statistics.** This is **stratified random sampling**: the split is drawn separately inside each stratum (kind of writing × author), so
both parts keep the same mix. The seed makes the "random" draw repeatable.
''')

code(r'''
from app.training.split import stratified_split

texts, labels = corpus["text"].tolist(), corpus["label"].to_numpy()
kinds = corpus["source"].to_numpy()
kind_names = sorted(set(kinds))
strata = np.array([kind_names.index(k) for k in kinds]) * 2 + labels          # one stratum per (kind, author)
train_idx, test_idx = stratified_split(labels, TEST_SIZE, SEED, strata=strata)
y, study_kinds = labels[train_idx], kinds[train_idx]

print(f"Study set: {len(train_idx):,} texts   Test set: {len(test_idx):,} texts   (no text is in both: {set(train_idx).isdisjoint(test_idx)})")
pd.DataFrame({"study": pd.Series(study_kinds).value_counts(), "test": pd.Series(kinds[test_idx]).value_counts()}).assign(
    test_share=lambda d: (d.test / (d.study + d.test)).round(3))
''')

# ============================================================================================ 6
md(r'''
## Stage 6. Measure every passage (feature engineering)

**What.** Three steps.

1. **Cut every text into passages** of about 40 words (whole sentences). The model scores passages, never whole texts.
2. **Measure 18 things** in each passage: sentence shape, word choice, specifics, voice and punctuation.
3. **Learn two word tables** from the study texts: how common each word is overall (for "word surprise"), and how much more often
   each everyday word appears in AI text than in human text (for "everyday-word evidence").

**Why passages.** A 300-word human abstract and a 50-word AI abstract now both become 40-word units, so length cannot leak into the score.
That is how the confounder from Stage 3 is **controlled by design**.

📊 **The statistics.**
* Each measurement is an **estimator** computed from a small sample of words, so it is noisy. Averaging over a text's passages reduces that noise (Stage 12).
* The word tables use **add-one (Laplace) smoothing**: $P(w \mid \text{group}) = \dfrac{\text{count}(w) + 1}{N + V}$, so an unseen word never gets probability 0.
* **Cross-fitting.** A text's word evidence is computed from a table that was counted *without* that text. Otherwise the table would already
  "know" the text's label and the measurement would look better than it is. This is the same idea as cross-validation, applied to a measurement.
''')

code(r'''
from app.features.passages import split_into_passages
from app.features.catalog import FEATURE_INFO, FEATURE_FAMILIES
from app.features.text_features import FEATURE_NAMES, extract_features
from app.training.split import assign_folds
from app.training.study_set import learn_tables, measure, one_passage_per_text, read_passages

LABEL = {f["name"]: f["label"] for f in FEATURE_INFO}
print(f"{len(FEATURE_NAMES)} measurements in {len(FEATURE_FAMILIES)} families:")
for family in FEATURE_FAMILIES:
    print(f"  {family['label']:15} " + ", ".join(LABEL[n] for n in family["features"]))

t0 = time.time()
passages = read_passages(texts, train_idx, PASSAGE_WORDS, MIN_WORDS)                 # steps 1 and 2 for every study text
everyone = np.arange(len(train_idx))
fold_of = assign_folds(y, CV_FOLDS, SEED)                                            # a fold number for every study text
tables, evidence_by_fold = learn_tables(passages, y, study_kinds, everyone, fold_of, CV_FOLDS, 0.02)   # step 3, cross-fitted
matrices = [measure(passages, i, tables.frequency, evidence_by_fold[fold_of[i]]) for i in everyone]   # 18 numbers per passage
n_passages = sum(len(m) for m in matrices)
print(f"\n{n_passages:,} passages measured in {len(train_idx):,} study texts ({time.time() - t0:.0f} s)")
''')

code(r'''
# One text, to see what the model sees: its passages and a few of the measurements of the first passage.
sample = texts[train_idx[3]]
spans = split_into_passages(sample, PASSAGE_WORDS)
print(f"A study text of {len(tokenize_words(sample))} words is cut into {len(spans)} passages. The first passage:\n")
print("   ", sample[spans[0][0]:spans[0][1]][:330].replace("\n", " "), "...\n")
first = extract_features(sample[spans[0][0]:spans[0][1]], tables, MIN_WORDS)
pd.Series({LABEL[n]: round(first[n], 3) for n in FEATURE_NAMES}, name="first passage").to_frame()
''')

code(r'''
# The everyday-word table. Only words found in at least 2% of the texts of EVERY kind of writing are counted,
# so a topic word ("patients", "stocks") cannot give a text away.
word_table = pd.DataFrame(tables.evidence.table()).rename(
    columns={"human_per_10k": "human uses per 10,000 words", "ai_per_10k": "AI uses per 10,000 words", "evidence": "evidence = ln P(w|AI) - ln P(w|human)"})
print(f"{len(word_table)} everyday words. The strongest in each direction:")
display(pd.concat([word_table.head(8), word_table.tail(8)]).round(2))
''')

code(r'''
# For the description and the tests below we need INDEPENDENT observations, so we take one random passage from each study text.
x, passage_words = one_passage_per_text(matrices, passages.lengths, np.random.default_rng(SEED))
sample_df = pd.DataFrame(x, columns=FEATURE_NAMES).assign(author=np.where(y == 1, "AI", "human"), kind=study_kinds)
print(f"{len(sample_df):,} passages, one per study text. Passage length is now nearly the same in both groups:")
print(pd.Series(passage_words).groupby(np.where(y == 1, "AI", "human")).agg(["median", "mean"]).round(1))
''')

# ============================================================================================ 7
md(r'''
## Stage 7. Describe each group

**What.** Summarise every measurement separately for human and AI passages.

**Why.** Before any model, we should be able to *see* how the groups differ, and how much they overlap.

📊 **The statistics.** Mean and median (centre), standard deviation and quartiles (spread), skewness (shape).
Where the mean and median disagree, the distribution is skewed and a bell curve is only a rough description of it.
''')

code(r'''
from app.analysis.descriptive import describe

rows = []
for j, name in enumerate(FEATURE_NAMES):
    h, a = describe(x[y == 0, j]), describe(x[y == 1, j])
    rows.append({"measurement": LABEL[name], "human mean": h.mean, "human SD": h.std, "human median": h.median,
                 "AI mean": a.mean, "AI SD": a.std, "AI median": a.median, "skew (human)": h.skewness, "skew (AI)": a.skewness})
describe_table = pd.DataFrame(rows).set_index("measurement").round(2)
describe_table
''')

code(r'''
# The six measurements with the largest gaps between the groups (largest |Cohen's d|, computed in Stage 8).
from app.analysis.hypothesis import welch_t_test

tests = {name: welch_t_test(x[y == 0, j], x[y == 1, j]) for j, name in enumerate(FEATURE_NAMES)}
clearest = sorted(FEATURE_NAMES, key=lambda n: -abs(tests[n].cohens_d))[:6]
fig, axes = plt.subplots(2, 3, figsize=(12, 5.6))
for ax, name in zip(axes.ravel(), clearest):
    j = FEATURE_NAMES.index(name)
    lo, hi = np.percentile(x[:, j], [1, 99])
    bins = np.linspace(lo, hi if hi > lo else lo + 1, 30)
    ax.hist(x[y == 0, j], bins=bins, density=True, alpha=0.55, color=HUMAN, label="human")
    ax.hist(x[y == 1, j], bins=bins, density=True, alpha=0.55, color=AI, label="AI")
    ax.axvline(x[y == 0, j].mean(), color=HUMAN, ls="--"); ax.axvline(x[y == 1, j].mean(), color=AI, ls="--")
    ax.set_title(f"{LABEL[name]}  (d = {tests[name].cohens_d:+.2f})", fontsize=10); ax.set_yticks([])
axes[0, 0].legend()
plt.suptitle("Human and AI passages, side by side (dashed lines are the means)"); plt.tight_layout(); plt.show()
''')

# ============================================================================================ 8
md(r'''
## Stage 8. Test whether the groups really differ

**What.** For each measurement: is the gap between the human mean and the AI mean real, or could chance explain it?

**Why.** With thousands of passages almost any gap is "statistically significant". So we report two things: whether the gap is real
(the p-value) and whether it is big enough to matter (the effect size).

📊 **The statistics.**
* **Welch's t-test** for two independent samples with unequal variances: $t = \dfrac{\bar x_1 - \bar x_2}{\sqrt{s_1^2/n_1 + s_2^2/n_2}}$.
  $H_0$: the two groups have the same mean.
* **Cohen's d**: the gap in pooled standard deviations (about 0.2 small, 0.5 medium, 0.8 large).
* **Holm correction**: 18 tests at 5% would give a $1 - 0.95^{18} \approx 60\%$ chance of at least one false alarm, so the p-values are adjusted.
* **Mann–Whitney U**: a rank test that does not assume a bell curve, as a second opinion.
''')

code(r'''
from app.analysis.multiple_testing import holm

p_holm = holm([tests[n].p_value for n in FEATURE_NAMES])
rows = []
for name, adjusted in zip(FEATURE_NAMES, p_holm):
    t, j = tests[name], FEATURE_NAMES.index(name)
    varies = np.ptp(x[:, j]) > 0
    rows.append({"measurement": LABEL[name], "human - AI": t.mean_difference, "95% CI low": t.ci_low, "95% CI high": t.ci_high,
                 "t": t.t_statistic, "Cohen's d": t.cohens_d, "effect": t.effect_label, "p (Holm)": adjusted,
                 "p (rank test)": sp.mannwhitneyu(x[y == 0, j], x[y == 1, j]).pvalue if varies else 1.0})
test_table = pd.DataFrame(rows).set_index("measurement").sort_values("Cohen's d", key=abs, ascending=False)
print(f"Chance of at least one false alarm in {len(FEATURE_NAMES)} uncorrected tests at 5%: {1 - 0.95 ** len(FEATURE_NAMES):.0%}")
test_table.style.format({"human - AI": "{:+.2f}", "95% CI low": "{:.2f}", "95% CI high": "{:.2f}", "t": "{:+.1f}", "Cohen's d": "{:+.2f}",
                         "p (Holm)": "{:.2g}", "p (rank test)": "{:.2g}"})
''')

md(r'''
**Does a gap point the same way in every kind of writing?** A single average can hide the answer. Below, Cohen's d is computed again
*inside each kind of writing*. Blue cells: humans score higher. Purple cells: AI scores higher. A row that changes colour is a measurement
that means one thing in one kind of writing and the opposite in another. This is the reason a simple model will struggle in Stage 10.
''')

code(r'''
effects = pd.DataFrame({kind: {LABEL[n]: welch_t_test(x[(study_kinds == kind) & (y == 0), j], x[(study_kinds == kind) & (y == 1), j]).cohens_d
                               for j, n in enumerate(FEATURE_NAMES)} for kind in kind_names})
same_direction = effects.apply(lambda r: len({np.sign(v) for v in r if abs(v) >= 0.1}) == 1, axis=1)
print(f"{int(same_direction.sum())} of {len(effects)} measurements point the same way in every kind of writing.")

fig, ax = plt.subplots(figsize=(9, 6.2))
two_tone = plt.matplotlib.colors.LinearSegmentedColormap.from_list("human_ai", [AI, "#ffffff", HUMAN])
image = ax.imshow(effects.values, cmap=two_tone, vmin=-1.2, vmax=1.2, aspect="auto")
ax.set_xticks(range(len(effects.columns))); ax.set_xticklabels([c.replace("hc3-", "").replace("kaggle-", "") for c in effects.columns], rotation=30, ha="right")
ax.set_yticks(range(len(effects))); ax.set_yticklabels([f"{name}{'' if ok else '  (flips)'}" for name, ok in zip(effects.index, same_direction)])
for i in range(effects.shape[0]):
    for k in range(effects.shape[1]):
        ax.text(k, i, f"{effects.values[i, k]:+.1f}", ha="center", va="center", fontsize=8)
plt.colorbar(image, label="Cohen's d (human minus AI)"); plt.title("Effect size inside each kind of writing"); plt.tight_layout(); plt.show()
''')

# ============================================================================================ 9
md(r'''
## Stage 9. From evidence to probability: Bayes' theorem

**What.** Turn "how common is this among AI passages?" into "how likely is AI, given this?".

📊 **The statistics.** For an event $F$ (for example "the measurement is above a cut-off") and $A$ = "the passage is AI":

$$P(A \mid F) = \frac{P(F \mid A)\,P(A)}{P(F)}, \qquad P(F) = P(F \mid A)P(A) + P(F \mid \bar A)P(\bar A)$$

The cell below does it twice for the clearest measurement: with the formula, and by plain counting. The two answers must agree.
''')

code(r'''
from app.analysis.bayes import bayes_posterior

name = clearest[0]
j = FEATURE_NAMES.index(name)
human_values, ai_values = x[y == 0, j], x[y == 1, j]
cutoff = (human_values.mean() + ai_values.mean()) / 2
prior = float((y == 1).mean())
result = bayes_posterior(float((ai_values > cutoff).mean()), float((human_values > cutoff).mean()), prior)
by_counting = (ai_values > cutoff).sum() / ((ai_values > cutoff).sum() + (human_values > cutoff).sum())

print(f'F = "{LABEL[name].lower()} is above {cutoff:.2f}",  A = "the passage is AI"\n')
print(f"P(F | A)     = {result.p_f_given_a:.3f}   share of AI passages above the cut-off")
print(f"P(F | not A) = {result.p_f_given_not_a:.3f}   share of human passages above it")
print(f"P(A)         = {prior:.3f}   share of AI passages in the study sample (the prior)")
print(f"P(F)         = {result.p_f:.3f}   by the law of total probability")
print(f"\nBayes:    P(A | F) = {result.p_f_given_a:.3f} x {prior:.3f} / {result.p_f:.3f} = {result.posterior:.4f}")
print(f"Counting: AI passages above the cut-off / all passages above it = {by_counting:.4f}")
assert abs(result.posterior - by_counting) < 1e-9
''')

md(r'''
**The same idea, one word at a time.** In 1964 Mosteller and Wallace settled who wrote the disputed *Federalist Papers* by counting everyday words
and applying Bayes' theorem. The "everyday-word evidence" measurement does exactly that. For each word $w$ in the table of Stage 6,

$$\text{evidence}(w) = \ln \frac{P(w \mid \text{AI})}{P(w \mid \text{human})}$$

is a **log-likelihood ratio**: positive if the word is more typical of AI text. A passage's score is the average over its words.
''')

code(r'''
phrase = "it is important to note that this can help in several ways"
words = tokenize_words(phrase)
print(f'"{phrase}"\n')
for w in words:
    in_table = w in tables.evidence.vocabulary
    print(f"  {w:10} P(w|AI) = {tables.evidence.probability(w, 'ai'):.5f}   P(w|human) = {tables.evidence.probability(w, 'human'):.5f}   "
          f"evidence = {tables.evidence.word(w):+.2f}{'' if in_table else '   (not an everyday word: pooled with all other words)'}")
print(f"\nAverage evidence per word: {tables.evidence.evidence(words):+.3f}   (positive = the wording leans AI)")
''')

# ============================================================================================ 10
md(r'''
## Stage 10. Train and compare models

**What.** Three models, from simple to flexible:

1. **Gaussian Naive Bayes** (the model in the proposal): each measurement follows a bell curve in each group, and the measurements are independent.
2. **Full-covariance Gaussian (QDA)**: drops the independence assumption.
3. **Gradient-boosted decision trees**: adds up 300 small trees, each correcting the last. A measurement's meaning can depend on the others.

**Why compare.** Stage 8 showed that a gap can flip between kinds of writing. One bell curve per group cannot express that.

📊 **The statistics.**
* **Cross-validation.** The study texts are cut into 5 folds. Each fold is scored by a model trained on the other four, so every text is predicted by a model that never saw it.
* **AIC and BIC** reward fit but charge for parameters: $\text{AIC} = 2k - 2\ln L$, $\text{BIC} = k \ln n - 2 \ln L$. They need a likelihood, so they exist for the first two models only.
* **Weights.** Every cell (kind of writing × author) gets the same total weight when the trees are trained (post-stratification), so the largest dataset cannot dominate.
''')

code(r'''
from app.classifiers.boosted_trees import BoostedModel
from app.evaluation.metrics import auc
from app.classifiers.gaussian_qda import GaussianQDA
from app.classifiers.naive_bayes import GaussianNaiveBayes
from app.training.model_selection import cross_validated_log_odds
from app.training.pipeline import DEFAULT_BOOST_DEPTH
from app.training.study_set import passage_training_set

BOOST = {"max_depth": DEFAULT_BOOST_DEPTH, "max_iter": 300, "learning_rate": 0.1}      # the settings of the app's model
nb = GaussianNaiveBayes.fit(FEATURE_NAMES, x[y == 0], x[y == 1])
qda = GaussianQDA.fit(FEATURE_NAMES, x[y == 0], x[y == 1])

t0 = time.time()
cv = cross_validated_log_odds(x, y, matrices, study_kinds, fold_of, SEED, BOOST)      # out-of-fold scores for every study text
rows = []
for key, label, model in (("nb_text", "Naive Bayes", nb), ("qda_text", "Full Gaussian (QDA)", qda), ("boosted_text", "Boosted trees", None)):
    scores = cv[key]
    row = {"model": label, "CV accuracy": ((scores >= 0) == y).mean(), "CV AUC": auc(y, scores)}
    if model is not None:
        k, ll = model.n_parameters, model.joint_log_likelihood(x, y)
        row.update({"parameters": k, "AIC": 2 * k - 2 * ll, "BIC": k * math.log(len(y)) - 2 * ll})
    rows.append(row)
comparison = pd.DataFrame(rows).set_index("model")
print(f"{CV_FOLDS}-fold cross-validation on whole study texts ({time.time() - t0:.0f} s)")
comparison.style.format({"CV accuracy": "{:.1%}", "CV AUC": "{:.3f}", "parameters": "{:.0f}", "AIC": "{:,.0f}", "BIC": "{:,.0f}"}, na_rep="not defined")
''')

code(r'''
# The model the app uses: boosted trees trained on every passage of every study text.
px, py, pw = passage_training_set(matrices, y, everyone, study_kinds)                 # passages, labels, weights
boosted = BoostedModel.fit(FEATURE_NAMES, px, py, pw, seed=SEED, **BOOST)
print(f"Trained on {len(px):,} passages. Baseline (a passage with every measurement at its median): {boosted.baseline_log_odds:+.3f} log-odds")
''')

# ============================================================================================ 11
md(r'''
## Stage 11. Calibrate the probabilities

**What.** Rescale the model's raw score so that the probabilities mean what they say.

**Why.** A model can rank texts well and still be over-confident. If it says "90%" for a group of texts, about 90% of them should really be AI.

📊 **The statistics.** **Platt scaling** fits a logistic regression with one input, the raw log-odds $s$: $\;P(\text{AI}) = \dfrac{1}{1 + e^{-(a s + b)}}$.
It is fitted on the **out-of-fold** scores from Stage 10, never on scores the model produced for texts it had trained on.
''')

code(r'''
from app.evaluation.calibration import PlattCalibrator, reliability_bins

calibrator = PlattCalibrator.fit(cv["boosted_text"], y)
print(f"calibrated log-odds = {calibrator.slope:.3f} x raw + ({calibrator.intercept:+.3f})")

fig, ax = plt.subplots(figsize=(4.4, 4.2))
for name, probabilities, colour in (("raw", expit(cv["boosted_text"]), "#9aa0a8"), ("calibrated", calibrator.probability(cv["boosted_text"]), AI)):
    bins = [b for b in reliability_bins(probabilities, y) if b["count"] > 0]
    ax.plot([b["mean_predicted"] for b in bins], [b["observed"] for b in bins], "o-", color=colour, label=name)
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set(xlabel="predicted probability of AI", ylabel="share that really is AI", title="Reliability (study set, out-of-fold)")
ax.legend(); plt.tight_layout(); plt.show()
''')

# ============================================================================================ 12
md(r'''
## Stage 12. Predict and explain a single text

**What.** Score one text the way the app does, and split the score between the measurements.

📊 **The statistics.**
* **Log-odds.** $\ln\frac{p}{1-p}$ turns a probability into a number that can be added and averaged; 0 means 50/50.
* **Averaging.** The text's score is the **mean** of its passages' log-odds, so a long text is not automatically more extreme.
* **A confidence interval** from the spread between passages: $\bar s \pm t_{n-1} \cdot \dfrac{\text{SD}}{\sqrt n}$.
* **Shapley values.** A tree model's score is not a simple sum. To give each measurement its share, switch the measurements from "typical" to
  this text's values one at a time, in many random orders, and average what each one adds. The shares always add up exactly to the score.
''')

code(r'''
from app.inference.scoring import TextScorer

group_means = {n: (float(x[y == 0, j].mean()), float(x[y == 1, j].mean())) for j, n in enumerate(FEATURE_NAMES)}
scorer = TextScorer(boosted, calibrator, tables, MIN_WORDS, PASSAGE_WORDS, group_means, float((y == 1).mean()))

example_index = next(i for i in test_idx if labels[i] == 1 and 120 <= len(tokenize_words(texts[i])) <= 220)   # an unseen AI text
example = texts[example_index]
score = scorer.score(example)
print(f"An unseen test text ({kinds[example_index]}, really AI), {len(tokenize_words(example))} words, {len(score.passages)} passages\n")
for k, p in enumerate(score.passages, 1):
    print(f"  passage {k}: {p.word_count:3} words   log-odds {p.raw_log_odds:+.2f}   chance of AI {calibrator.probability(np.array([p.raw_log_odds]))[0]:.1%}")
print(f"\nMean log-odds {score.raw_log_odds:+.3f}  ->  calibrated {score.calibrated_log_odds:+.3f}  ->  P(AI | text) = {score.probability_ai:.1%}")
if score.interval:
    print(f"95% interval from the spread between passages: {score.interval[0]:.1%} to {score.interval[1]:.1%}")
''')

code(r'''
# The evidence ledger: baseline + every measurement's share = the score.
ledger = pd.DataFrame([{"measurement": LABEL[c.feature], "this text": c.value, "human average": c.human_mean, "AI average": c.ai_mean, "evidence": c.evidence}
                       for c in score.contributions]).set_index("measurement").sort_values("evidence", key=abs, ascending=False)
total = score.baseline_log_odds + ledger["evidence"].sum()
print(f"baseline {score.baseline_log_odds:+.3f}  +  evidence {ledger['evidence'].sum():+.3f}  =  {total:+.3f}   (the score above: {score.raw_log_odds:+.3f})")
assert abs(total - score.raw_log_odds) < 1e-6, "the shares must add up exactly"

fig, ax = plt.subplots(figsize=(7.5, 5))
top = ledger.iloc[::-1]
ax.barh(top.index, top["evidence"], color=[AI if v > 0 else HUMAN for v in top["evidence"]])
ax.axvline(0, color="k", lw=1); ax.set(xlabel="evidence in log-odds  (left: toward human, right: toward AI)", title="What moved this text's score")
plt.tight_layout(); plt.show()
ledger.head(8).round(3)
''')

# ============================================================================================ 13
md(r'''
## Stage 13. Evaluate on the unseen test set

**What.** Now, and only now, open the test set. Score every test text exactly as the app would.

📊 **The statistics.**
* **Confusion matrix** and the rates read from it: accuracy, recall (AI caught), specificity (humans cleared).
* **ROC curve and AUC**: the probability that a random AI text gets a higher score than a random human text.
* **Bootstrap confidence interval**: resample the test texts with replacement 1,000 times and see how much the AUC moves.
''')

code(r'''
from app.evaluation.metrics import bootstrap_interval, evaluate, roc_curve

t0 = time.time()
test_scores = [scorer.score(texts[i], explain=False) for i in test_idx]               # explain=False: the score only, which is faster
y_test = labels[test_idx]
p_test = np.array([s.probability_ai for s in test_scores])
kinds_test = kinds[test_idx]

e = evaluate(y_test.tolist(), (p_test >= 0.5).astype(int).tolist())
specificity = e.true_negative / (e.true_negative + e.false_positive)
low, high = bootstrap_interval(auc, y_test, p_test, n_boot=1000, seed=SEED)
print(f"{len(test_idx):,} unseen texts scored in {time.time() - t0:.0f} s\n")
print(pd.DataFrame([[e.true_negative, e.false_positive], [e.false_negative, e.true_positive]],
                   index=["really human", "really AI"], columns=["model said human", "model said AI"]), "\n")
print(f"Accuracy {e.accuracy:.1%}   AI caught (recall) {e.recall:.1%}   humans cleared (specificity) {specificity:.1%}")
print(f"AUC {auc(y_test, p_test):.3f}   95% bootstrap interval {low:.3f} to {high:.3f}")

fpr, tpr = roc_curve(y_test, p_test)
fig, ax = plt.subplots(figsize=(4.4, 4.2))
ax.plot(fpr, tpr, color=AI, lw=2); ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set(xlabel="false alarm rate (humans flagged)", ylabel="AI caught", title=f"ROC curve (AUC = {auc(y_test, p_test):.3f})"); plt.tight_layout(); plt.show()
''')

code(r'''
# One overall number can hide a weak spot, so: the same result for each kind of writing.
rows = []
for kind in kind_names:
    m = kinds_test == kind
    ek = evaluate(y_test[m].tolist(), (p_test[m] >= 0.5).astype(int).tolist())
    rows.append({"kind of writing": kind, "texts": int(m.sum()), "accuracy": ek.accuracy, "AI caught": ek.recall,
                 "humans cleared": ek.true_negative / max(ek.true_negative + ek.false_positive, 1), "AUC": auc(y_test[m], p_test[m])})
by_kind = pd.DataFrame(rows).set_index("kind of writing")
by_kind.style.format({"accuracy": "{:.1%}", "AI caught": "{:.1%}", "humans cleared": "{:.1%}", "AUC": "{:.3f}"})
''')

# ============================================================================================ 14
md(r'''
## Stage 14. Diagnose: should we trust this accuracy?

Three checks, each aimed at a way the headline number could mislead.

1. **Is length doing the work?** Score single passages of 40 to 60 words only, so both groups have the same length.
2. **Does it work on writing it has never studied?** For each kind of writing, train everything again *without* that kind, then score that kind's test texts.
   This is the honest preview of a text a user pastes: it may be unlike anything in the study set.
3. **Which measurements does the model rely on?** Shuffle one measurement among the test passages (which breaks its link with the answer) and see how far the AUC falls.

📊 **The statistics.** Check 1 controls a **confounder**. Check 2 measures **generalisation** beyond the sampled population (the cost of the sampling bias in Stage 2).
Check 3 is **permutation importance**.
''')

code(r'''
# Check 1: equal-length passages
rows_x, rows_y, rows_raw = [], [], []
for s, label in zip(test_scores, y_test):
    for p in s.passages:
        if 40 <= p.word_count <= 60:
            rows_x.append([p.features[n] for n in FEATURE_NAMES]); rows_y.append(label); rows_raw.append(p.raw_log_odds)
band_x, band_y, band_p = np.array(rows_x), np.array(rows_y), calibrator.probability(np.array(rows_raw))
eb = evaluate(band_y.tolist(), (band_p >= 0.5).astype(int).tolist())
band_specificity = eb.true_negative / (eb.true_negative + eb.false_positive)
print(f"{len(band_y):,} single passages of 40-60 words: balanced accuracy {(eb.recall + band_specificity) / 2:.1%}, AUC {auc(band_y, band_p):.3f}")
print("A single 40-word passage is a harder task than a whole text, so this is lower. It is far above 50%: length is not what the model reads.")
''')

code(r'''
# Check 2: leave one kind of writing out (word tables AND model are learned from the other kinds only)
rows = []
if len(kind_names) > 1:
    t0 = time.time()
    for kind in kind_names:
        members = np.flatnonzero(study_kinds != kind)
        folds = assign_folds(y[members], CV_FOLDS, SEED)
        other_tables, other_by_fold = learn_tables(passages, y, study_kinds, members, folds, CV_FOLDS, 0.02)
        other_matrices = [measure(passages, i, other_tables.frequency, other_by_fold[f]) for i, f in zip(members, folds)]
        ox, oy, ow = passage_training_set(other_matrices, y[members], np.arange(len(members)), study_kinds[members])
        other_model = BoostedModel.fit(FEATURE_NAMES, ox, oy, ow, seed=SEED, **BOOST)
        other_scorer = TextScorer(other_model, PlattCalibrator(1.0, 0.0), other_tables, MIN_WORDS, PASSAGE_WORDS, {}, 0.5)
        held = [i for i in test_idx if kinds[i] == kind]
        raw = np.array([other_scorer.score(texts[i], explain=False).raw_log_odds for i in held])
        truth = labels[held]
        unseen_balanced = ((raw[truth == 1] >= 0).mean() + (raw[truth == 0] < 0).mean()) / 2
        seen = by_kind.loc[kind]
        rows.append({"kind of writing": kind, "when studied": (seen["AI caught"] + seen["humans cleared"]) / 2, "when never studied": unseen_balanced})
    unseen = pd.DataFrame(rows).set_index("kind of writing")
    print(f"Balanced accuracy on the same test texts ({time.time() - t0:.0f} s). 50% is a coin toss.")
    ax = unseen.plot.barh(color=[HUMAN, "#f59e2b"], figsize=(8, 3.6), width=0.75); ax.axvline(0.5, color="k", ls="--", lw=1)
    ax.set(xlim=(0.3, 1), xlabel="balanced accuracy", ylabel=""); plt.tight_layout(); plt.show()
    display(unseen.style.format("{:.1%}"))
    print(f"Average: {unseen['when studied'].mean():.1%} when the kind was studied, {unseen['when never studied'].mean():.1%} when it never was.")
''')

code(r'''
# Check 3: permutation importance on the equal-length test passages
rng = np.random.default_rng(SEED + 3)
base_auc = auc(band_y, boosted.log_odds(band_x))
drops = {}
for j, name in enumerate(FEATURE_NAMES):
    scrambled = []
    for _ in range(3):
        xs = band_x.copy(); xs[:, j] = rng.permutation(xs[:, j])
        scrambled.append(auc(band_y, boosted.log_odds(xs)))
    drops[LABEL[name]] = base_auc - float(np.mean(scrambled))
importance = pd.Series(drops).sort_values()
ax = importance.plot.barh(color=AI, figsize=(7.5, 5)); ax.set(xlabel=f"fall in AUC when the measurement is shuffled (from {base_auc:.3f})")
plt.title("Which measurements the model relies on"); plt.tight_layout(); plt.show()
''')

# ============================================================================================ 15
md(r'''
## Stage 15. Deploy: from notebook to web app

**What.** The web app does not retrain. `python scripts/train.py` runs these same stages once and saves two files:
`models/model.json` (every statistic shown in the app) and `models/model.joblib` (the trees). The Flask server loads them at start-up.

📊 **The statistics.** **Reproducibility**: with the same data and the same seed, the notebook and the training script must produce the same numbers.
The cell below checks that against the app's saved model.
''')

code(r'''
model_path = BACKEND / "models" / "model.json"
if QUICK:
    print("QUICK run: the notebook used a smaller sample, so its numbers are not compared with the app's model.")
elif not model_path.exists():
    print("No trained model found yet. Run:  python scripts/train.py   (in the backend folder)")
else:
    app_model = json.loads(model_path.read_text(encoding="utf-8"))
    app_eval = app_model["evaluation"]["text_level"]
    checks = {
        "study texts": (len(train_idx), app_model["split"]["train_rows"]),
        "test texts": (len(test_idx), app_model["split"]["test_rows"]),
        "test accuracy": (round(e.accuracy, 6), round(app_eval["confusion"]["accuracy"], 6)),
        "test AUC": (round(auc(y_test, p_test), 6), round(app_eval["auc"], 6)),
        "calibration slope": (round(calibrator.slope, 6), round(app_model["calibration"]["slope"], 6)),
    }
    print(pd.DataFrame(checks, index=["this notebook", "the app's model"]).T)
    same = all(a == b for a, b in checks.values())
    print("\nReproduction check:", "PASSED, the notebook and the app agree." if same else "DIFFERENT. Retrain the app (python scripts/train.py) so both use the same data and code.")
''')

# ============================================================================================ 16
md(r'''
## Stage 16. Monitor and maintain

A model is a snapshot of its data. Things to watch, and what the statistics say about each:

* **Drift.** Language models change. The AI texts here come from a handful of systems at particular times (ChatGPT in late 2022, five newer models
  in 2024); later models write differently, so the distributions of Stage 7 shift and the rules learned can go out of date. Retrain when new
  labelled text is available.
* **New kinds of writing.** Stage 14 showed accuracy falls on a kind of writing that was never studied. Emails, chat messages and social posts are not in
  the study set, so scores for them deserve less trust. The cure is more varied data, not a cleverer model.
* **First-person and edited AI text.** The AI texts are impersonal answers and abstracts. AI text written as "I", or edited by a person, is likely to be missed.
* **False alarms.** Formal human writing (encyclopedia or textbook prose) shares the measured habits of AI text and is the most likely to be wrongly flagged.
* **Use.** The score is an estimate, never proof. It must not be used on its own to accuse anyone.

## Summary: where probability and statistics appeared

| Concept | Where |
|---|---|
| Populations, samples, sampling bias | Stages 2, 14 |
| Stratified random sampling | Stage 5 |
| Confounding variable, controlled by design | Stages 3, 6, 14 |
| Descriptive statistics, distributions, skewness | Stage 7 |
| Hypothesis testing (Welch t), p-values, confidence intervals | Stage 8 |
| Effect size (Cohen's d), multiple testing (Holm), rank test | Stage 8 |
| Conditional probability, Bayes' theorem, law of total probability | Stage 9 |
| Likelihood ratios, add-one (Laplace) smoothing | Stages 6, 9 |
| Naive Bayes, the independence assumption | Stage 10 |
| Cross-validation, cross-fitting | Stages 6, 10 |
| Model selection: AIC and BIC | Stage 10 |
| Logistic model, calibration | Stage 11 |
| Log-odds, sampling distribution of a mean, t-interval | Stage 12 |
| Shapley values (a fair split of a sum) | Stage 12 |
| Confusion matrix, ROC and AUC | Stage 13 |
| Bootstrap confidence interval | Stage 13 |
| Permutation importance | Stage 14 |
''')

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
})
OUT.parent.mkdir(parents=True, exist_ok=True)
nbformat.write(nb, OUT)
print(f"wrote {OUT} ({len(cells)} cells)")

if "--execute" in sys.argv:
    import time

    from nbclient import NotebookClient

    started = time.time()
    client = NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(OUT.parent)}})
    client.execute()
    nbformat.write(nb, OUT)
    print(f"executed in {time.time() - started:.0f} s")
