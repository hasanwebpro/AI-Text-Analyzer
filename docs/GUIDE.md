# Learn how it works

Read this from top to bottom once. It takes about 20 minutes.

## 1. What the project is

You give it a text (typed, PDF or Word). It answers one question: **how likely is it that an AI wrote this?**

The answer is a chance from 0% to 100%, not a yes or no. It also shows why.

| Chance of AI | What the app says |
|---|---|
| below 35% | likely human |
| 35% to 65% | can't tell |
| above 65% | likely AI |

## 2. Run it

1. Double-click `run.bat`. The app opens in your browser.
2. To see the statistics step by step, open `notebooks/AI_Text_Analyzer_ML_Lifecycle.ipynb` in Anaconda (JupyterLab) and press **Run All**.

## 3. Where everything is

```
backend/        the Python code (statistics, model, web server)
frontend/       the web page (React)
notebooks/      the same steps, shown one by one with outputs
docs/           this guide, the research paper (report/), the slides (slides/)
run.bat         starts the app
```

Inside `backend/app/`, the folders are in the order the work happens:

| Folder | Job in one line |
|---|---|
| `preprocessing/` | read the data and clean it |
| `features/` | turn a text into numbers |
| `analysis/` | describe and test those numbers |
| `classifiers/` | the models |
| `evaluation/` | how good is the model |
| `training/` | runs all of the above and saves the model |
| `inference/` | scores one new text |
| `services/`, `api/` | connect the model to the web page |

## 4. One text, five steps

| Step | What happens | File | Statistics idea |
|---|---|---|---|
| 1. Cut | The text is split into pieces of about 40 words | `features/passages.py` | removes the effect of length |
| 2. Measure | 18 numbers per piece (sentence length, commas, figures and so on) | `features/text_features.py` | random variables |
| 3. Combine | 300 small decision trees turn the 18 numbers into a score | `classifiers/boosted_trees.py` | conditional probability |
| 4. Calibrate | The score becomes an honest percentage | `evaluation/calibration.py` | Platt scaling |
| 5. Explain | Each number's share of the score is worked out | `inference/scoring.py` | Shapley values |

## 5. The statistics, one idea at a time

All numbers here come from the trained model (`backend/models/model.json`).

### Data: study set and test set
We have **25,756** texts from 9 kinds of writing, about half human and half AI.
80% (**20,603**) are for learning. 20% (**5,153**) are locked away until the end.
*Why:* testing on texts the model has already seen would be like seeing the exam paper early.

### Mean and standard deviation
The **mean** is the average. The **standard deviation** says how spread out the values are.
Figures (digits) per 100 words: humans 2.29 on average, AI 0.80.

### Hypothesis test (Welch's t-test)
Start by assuming humans and AI have the same average. This is H0.
The **p-value** says how surprising our data would be if H0 were true. A tiny p-value means we reject H0.
Welch's version is used because the two groups do not have equal spread.

### Cohen's d: is the gap big?
With thousands of texts, even a tiny gap is "significant". **Cohen's d** measures the size of the gap.
Only one of our 18 measurements has a large gap (everyday words, d = 0.85). The rest are small.

### Holm correction
We run 18 tests. By luck alone, at least one false alarm is likely (about 60% if all gaps were zero).
Holm's method makes the p-values stricter to fix this.

### Bayes' theorem
It flips a probability around.

`P(AI | clue) = P(clue | AI) × P(AI) / P(clue)`

Our example: the clue is "the everyday words lean towards AI".

- P(clue | AI) = 0.599
- P(clue | human) = 0.300
- P(AI) = 0.510
- P(clue) = 0.599 × 0.510 + 0.300 × 0.490 = 0.453
- **P(AI | clue) = 0.599 × 0.510 / 0.453 = 0.675**

So seeing this clue raises the chance of AI from 51% to 68%.

### Bayes on single words
For 119 everyday words we compare how often each group uses them.
"important": about 20 times per 10,000 words in AI text, 4 in human text. It points to AI.
"three": 6 in human text, 2 in AI text. It points to human.

### Naive Bayes, and why we did not stop there
Naive Bayes assumes the 18 numbers are independent and bell-shaped. It was our first model.

| Model | Correct (cross-validation) |
|---|---|
| Naive Bayes | 65.6% |
| Gaussian that keeps correlations | 72.1% |
| Boosted trees | **87.7%** |

*Why the trees win:* 11 of the 18 numbers point one way in one kind of writing and the opposite way in another. One bell curve cannot say that. Trees can.

### Calibration
A score of 90% should be right about 90% of the time. **Platt scaling** stretches the raw score until it is.
The error between "what it says" and "what happens" fell from 0.092 to **0.011**.

### Shapley values: the "why"
Start from a typical text. Add this text's numbers one at a time and see how much each moves the score.
Average over many orders. The shares always add up exactly to the final score.

### Results on the 5,153 locked-away texts

| | Said human | Said AI |
|---|---|---|
| **Really human** | 2,191 | 334 (false alarm) |
| **Really AI** | 311 (missed) | 2,317 |

- **Accuracy** = (2,191 + 2,317) / 5,153 = **87.5%**
- **95% confidence interval** for accuracy: about 86.6% to 88.4%
- **AUC 0.948**: pick one AI text and one human text at random; 94.8% of the time the AI one gets the higher score.

### A lesson we learned: the length trap
Our first model scored 98%. Human abstracts were 285 words long and AI ones only 47, so the model was mostly measuring **length**. This is a **confounding variable**. Cutting every text into equal pieces fixed it.

## 6. How to study the code

Read in this order. Each file starts with a short note in plain words.

1. `backend/app/features/catalog.py`: the list of the 18 measurements.
2. `backend/app/features/passages.py`, then `text_features.py`.
3. `backend/app/analysis/`: `descriptive.py`, `hypothesis.py`, `bayes.py`.
4. `backend/app/training/pipeline.py`: the whole recipe in order.
5. `backend/app/inference/scoring.py`: how one text gets its score.

## 7. Questions you may be asked

**Is it proof that someone used AI?** No. It is an estimate. About 1 human text in 8 is wrongly flagged.

**What is it bad at?** Kinds of writing it never studied: accuracy falls from 85.9% to 68.4% on average.

**Why probability and not yes/no?** A probability shows how sure the tool is, and leaves room for "can't tell".

**p-value or AI probability, what is the difference?** The p-value is about the data (is the gap real?). The AI probability is about one text.

**Why average the pieces instead of adding them?** Adding would make long texts look more certain just because they are long.

**Why did you drop em dashes?** Writing habits like this change from one AI model to the next, so the rule would mislead.

**Does it work in Urdu?** No, English only. For other languages it says "can't tell".

## 8. Check that everything still works

```powershell
cd backend; .venv\Scripts\python -m pytest
```

```powershell
cd frontend; npm test
```
