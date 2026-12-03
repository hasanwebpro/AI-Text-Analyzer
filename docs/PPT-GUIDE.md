# Presentation guide: how the course is used in this project

Easy words, real numbers, and the exact file behind every claim. Paths are inside `backend/app/` unless they start with
`frontend/`. The sections follow the order of the slides.

## 1. The project in one sentence

It reads a text and gives the chance that AI wrote it, and it shows every statistics step behind that number.

**Say:** "This is not a black box. Every number on the screen comes from a formula from our course."

## 2. Data (sampling)

- Three public datasets, **25,756 texts** after cleaning, **9 kinds of writing**, about half human and half AI.
- **Stratified random split** before anything is learned: **20,603** texts to study, **5,153** kept aside to test.
- Cleaning removes clues that are not about writing, such as `**bold**` marks that only the AI texts had.
- A lesson in **confounding**: human abstracts averaged 285 words and AI ones 47, so a first version scored 98% by
  measuring length. Cutting every text into passages of about 40 words fixed it.

## 3. Machine learning 101: one folder per step

| Step | Folder | What happens | Course idea |
|---|---|---|---|
| 1. Data | `preprocessing/` | read and clean the datasets | population, sample, bias |
| 2. Features | `features/` | each passage becomes 18 numbers | random variables, rates, mean, SD |
| 3. Statistics | `analysis/` | describe both groups and test the gaps | t-test, p-value, effect size, Bayes |
| 4. Models | `classifiers/` | learn to separate human from AI | conditional probability, normal curve, trees |
| 5. Evaluation | `evaluation/` | check on unseen texts | confusion matrix, ROC/AUC, calibration |
| 6. Prediction | `inference/` | score a new text and explain it | log-odds, probability, confidence interval |

`training/` runs steps 1 to 5 in order and saves the model. `services/` and `api/` connect it to the web page.

```
AI-Text-Analyzer/
├── backend/               Python (Flask): all the statistics
│   ├── app/
│   │   ├── preprocessing/    1  data
│   │   ├── features/         2  features
│   │   ├── analysis/         3  statistics
│   │   ├── classifiers/      4  models
│   │   ├── evaluation/       5  evaluation
│   │   ├── inference/        6  prediction
│   │   ├── training/            runs the steps and saves the model
│   │   ├── services/            analyze a text, read PDF and Word files
│   │   └── api/                 web addresses (no statistics here)
│   ├── models/               the trained model
│   └── tests/                automated checks
├── frontend/src/          React page: screens, results, method, charts
├── notebooks/             the same steps in Anaconda, one section per step
└── docs/                  this guide, the report, the explainer
```

**Say:** "Open the folders from top to bottom and you read the machine learning lifecycle in order."

## 4. Features and descriptive statistics

- 18 measurements in five families: sentence shape, word choice, specifics, voice, punctuation. Each is a **random
  variable**. They are listed in `features/catalog.py`.
- For each group: **mean, median, standard deviation, quartiles, skewness** (`analysis/descriptive.py`), shown as
  histograms and box plots.
- Fitted distributions: normal, log-normal, gamma, beta, compared by **AIC** (`analysis/distributions.py`).

## 5. Hypothesis testing and Bayes

| Idea | File | Plain meaning | Our result |
|---|---|---|---|
| Welch's t-test | `analysis/hypothesis.py` | H0: both groups have the same mean | all 18 gaps are significant |
| Cohen's d (effect size) | `analysis/hypothesis.py` | how big the gap is | only 1 is medium or large: everyday words, d = −0.85 |
| Holm correction | `analysis/multiple_testing.py` | 18 tests mean about a 60% chance of a false alarm | p-values adjusted |
| Bayes' theorem | `analysis/bayes.py` | P(AI given clue) = P(clue given AI) × P(AI) ÷ P(clue) | 0.675 for the everyday-word clue |

**Say:** "Significant does not mean big. With thousands of passages, even tiny gaps pass the test."

## 6. The model, and one worked example

| Model (5-fold cross-validation) | Accuracy | AUC |
|---|---|---|
| Naive Bayes (assumes independent measurements) | 65.6% | 0.801 |
| Full-covariance Gaussian (keeps correlations) | 72.1% | 0.842 |
| Boosted decision trees (used by the app) | 87.7% | 0.949 |

Why trees win: 11 of the 18 measurements **change direction** between kinds of writing, and one bell curve per group
cannot describe that.

The "ChatGPT answer" button, step by step. Log-odds add up like a bank balance:

| Step | Log-odds |
|---|---|
| A typical passage (starting point) | +0.303 |
| Everyday words | +1.574 |
| Commas, word length and the other measurements together | +0.494 |
| Raw total (91.5%) | +2.371 |
| Calibrated: 1.860 × 2.371 − 0.043 | +4.368 |
| **Chance of AI: 1 ÷ (1 + e^−4.368)** | **98.7%** |

Each share is a **Shapley value** (`classifiers/boosted_trees.py`), so the shares always add up exactly to the score.

## 7. Results and honest limits

| On 5,153 unseen texts | Value |
|---|---|
| Accuracy | 87.5% |
| AI texts caught | 88.2% (2,317 of 2,628) |
| Human texts cleared | 86.8% (2,191 of 2,525) |
| AUC (95% bootstrap interval) | 0.948 (0.942 to 0.954) |
| Calibration error, before → after | 0.092 → 0.011 |
| Average on a kind of writing never studied | 68.4% balanced accuracy |

Limits to say yourself: English only; about 1 human text in 8 is wrongly flagged; weak on kinds of writing it never
studied (academic abstracts fall to 48.1%, a coin toss); editing can fool it; a score is an estimate, never proof.

## 8. Code design, interface and testing

### SOLID, with one real example each

| Principle | Easy meaning | Example in this project |
|---|---|---|
| **S** Single Responsibility | one file, one job | the verdict, the explanation sentence and the warnings are three files: `services/verdict.py`, `narrative.py`, `result_warnings.py` |
| **O** Open/Closed | add things without editing old logic | a new warning is one function plus one line in `RULES`; a new file type is one entry in `READERS`; a new model to compare is one entry in `TRAINERS` |
| **L** Liskov Substitution | any version can replace another | Naive Bayes, the Gaussian model and the trees all offer `log_odds`, so one cross-validation loop compares all three |
| **I** Interface Segregation | small interfaces | `classifiers/base.py`: score only, score plus likelihood, score plus explanation; trees are not forced to have AIC |
| **D** Dependency Inversion | depend on the idea, not the class | `TextScorer` asks for any explainable model; `create_app` plugs the parts together; screens use `useModel()` and `api/client.js` |

A new measurement is one function in `features/measures.py`, its entry (and family) in `features/catalog.py`, then
retraining.

The warning list (`services/result_warnings.py`), a good thing to show on a slide:

```python
RULES = (
    ("not_english", not_english),
    ("short_text", short_text),
    ("mixed_text", mixed_text),
    ("outside_training_range", outside_training_range),
    ("length_confound", length_confound),
)
```

### Material Design in the page

| Material idea | Where you see it |
|---|---|
| Colour roles | blue always means human, purple always means AI |
| Elevation | cards float a little; the top bar gets a shadow after you scroll |
| Outlined text field | the label sits on the border and turns blue while you type |
| Buttons | filled = main action, outlined = second action, chips = examples |
| State layers and ripple | a light tint on hover, a ripple where you press |
| Supporting pane | on wide screens the passage list and its reasons sit beside your text |
| Progressive disclosure | the answer shows first; all the math is behind one button |
| Motion and shine | screens fade in, bars grow, a light sweeps the answer once; none if reduced motion is on |

### Testing

- 384 backend tests: each statistic checked against a hand calculation or SciPy; the web API; security; file reading.
- 120 front-end tests: the screens, results, charts, top bar and ripple.
- After the code was reorganised, the app gave byte-for-byte the same answers and retraining produced the same model.

## Common questions

See the last part of [STATISTICS-EXPLAINED.md](STATISTICS-EXPLAINED.md): why Welch, why log-odds, why average
passages, why not only Naive Bayes, what a Shapley value is, and why calibration mattered.
