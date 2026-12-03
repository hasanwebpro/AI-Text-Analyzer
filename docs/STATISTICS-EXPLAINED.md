# How the statistics work

Every number below comes from the real trained model (`backend/models/model.json`), and this file is generated from it (`docs/generate_explainer.py`), so the numbers cannot drift. The model was trained on three public datasets: the Kaggle *AI and Human Text Dataset* of academic abstracts, *HC3* (answers by people and by ChatGPT) and *llm-generated-texts* (essays, news and stories by people, and by newer AI models). The same numbers appear on the results screen of the app, and the notebook `notebooks/AI_Text_Analyzer_ML_Lifecycle.ipynb` reproduces them step by step (its stage 15 checks that it learns the same model).

## The idea in five sentences

1. Cut the text into **passages** of about 40 words, so text length cannot tilt the score.
2. Measure **18 numbers** on each passage (sentence shape, word choice, specifics such as figures, voice, punctuation) and **119 everyday words**.
3. Learn from 20,603 labelled study texts how those numbers behave in human and in AI writing, and combine them with a model (**boosted decision trees**).
4. Split the score fairly between the measurements (**Shapley values**), so every score comes with its reasons, and every passage can be explained on its own.
5. **Calibrate** so that "80%" really means about 80%, give an interval when the text has enough passages, and say "can't tell" in the middle.

## What changed since the first version, and why it matters

Four discoveries, each a statistics lesson.

**1. A confounding variable (length).** The first version scored whole abstracts with four features and reported over 98% accuracy. But human abstracts average **285 words** and AI abstracts **47**, and "unique ÷ total words" falls as a text gets longer (correlation **−0.89** with word count). Without that feature accuracy dropped to 81%: most of the 98% was length, not style. The fix was to *control the confounder*: passages of equal size, vocabulary variety measured in fixed 20-word stretches (correlation with length now −0.03), and a separate evaluation on equal-length passages.

**2. A sample that is not the population (sampling bias).** A model trained on abstracts alone judged an ordinary ChatGPT answer "can't tell": it had never seen that kind of writing. So HC3 was added (five topics), and then essays, news and stories with texts from five newer models. Accuracy is now reported **for each of the 9 kinds of writing**, and again for a kind of writing the model *never studied*.

**3. A model that is too simple for the data.** With several kinds of writing the Naive Bayes model of the proposal manages only **65.6%** (cross-validated). The reason is visible in the data: **11 of the 18 measurements change direction between kinds of writing** (in abstracts the AI sentences are much shorter than the human ones; in finance answers they are longer). One bell curve per group cannot say that. Boosted trees reach **87.7%** and are still explained exactly, with Shapley values.

**4. Formatting that gives the answer away.** In one dataset the human texts separate paragraphs with one newline and the AI texts with a blank line, and 54% of the AI news articles contain `**bold**` words against none of the human ones; in another, the human answers were stored pre-tokenised (`do n't`). A model could score well by reading that instead of the writing, accuracy that would vanish on real text. These clues are removed when the data is loaded, and the measurements ignore markup.

## 1. Data, sample and split

- 26,619 rows; after removing 156 duplicates and 707 texts under 20 words: **25,756** texts (12,622 human, 13,134 AI): academic abstracts 5,939, finance questions 3,943, casual reddit explanations 3,808, medical questions 2,451, general questions 2,013, short stories 2,000, student essays 1,999, news articles 1,995, computer-science wiki 1,608.
- **Random 80/20 split by text**, stratified by kind of writing × author: **20,603** study texts and **5,153** test texts (2,525 human, 2,628 AI). The split happens *before anything is learned*, so no test text ever reaches the study set.
- The study texts give **95,526 passages**. To describe and test the measurements the study set uses **one random passage per text**, so every text counts once and the rows are independent samples.
- *Probability link:* a random sample is representative, so the test results estimate future performance, for texts like these.
- The two AI-side datasets are answers to prompts from a handful of systems (ChatGPT in late 2022; GPT-4 Turbo, GPT-4o, Claude 3 Opus, Llama 3 70B and Command R+ in 2024). The *llm-generated-texts* dataset states no license, so it is read from a folder that is not part of the repository and none of its texts are redistributed.

## 2. 18 measurements (random variables) and what they look like

Each measurement is a random variable whose distribution depends on the author. Study passages, one per text, sorted by the size of the gap (Cohen's d; positive means humans score higher):

| Measurement | Human: mean (SD) | AI: mean (SD) | Cohen's d | Effect |
|---|---|---|---|---|
| Everyday-word evidence | -0.01 (0.03) | 0.02 (0.04) | −0.85 | **large** |
| Figures | 2.29 (4.23) | 0.80 (1.91) | +0.45 | small |
| Punctuation | 16.39 (8.51) | 13.61 (5.75) | +0.38 | small |
| Semicolons and typed dashes | 0.24 (0.93) | 0.03 (0.27) | +0.31 | small |
| Words in capitals | 1.41 (3.68) | 0.59 (1.41) | +0.29 | small |
| Lower-case sentence starts | 0.04 (0.15) | 0.01 (0.05) | +0.29 | small |
| Word surprise | 11.16 (0.98) | 10.86 (1.06) | +0.29 | small |
| Formal connectives | 0.44 (0.99) | 0.76 (1.26) | −0.28 | small |
| Word length | 4.94 (0.75) | 5.13 (0.70) | −0.26 | small |
| Sentences opening with And, But, So | 0.03 (0.10) | 0.01 (0.06) | +0.20 | small |
| Questions and exclamations | 0.22 (0.97) | 0.09 (0.52) | +0.17 | negligible |
| Contractions | 0.99 (1.84) | 0.75 (1.48) | +0.14 | negligible |
| First person | 1.29 (2.60) | 1.02 (2.14) | +0.11 | negligible |
| Sentence rhythm | 7.06 (6.98) | 8.07 (10.80) | −0.11 | negligible |
| Addressing the reader | 1.46 (2.84) | 1.18 (2.68) | +0.10 | negligible |
| Sentence length | 23.53 (14.05) | 24.74 (14.11) | −0.09 | negligible |
| Vocabulary variety | 0.91 (0.05) | 0.91 (0.05) | +0.06 | negligible |
| Commas | 5.25 (3.98) | 5.06 (3.38) | +0.05 | negligible |

Two measurements are probability applied to language:

- **Word surprise** is the average of −log₂ P(word), with P estimated from the study texts with add-one smoothing. Rarer words carry more bits of surprise.
- **Everyday-word evidence** is Bayes on words, the method Mosteller and Wallace used in 1964 to decide who wrote the disputed *Federalist Papers*. For each of **119 everyday words** (words found in at least 2% of the texts of *every* kind of writing, so that a topic word like "patients" cannot give a text away), `evidence(w) = ln P(w | AI) − ln P(w | human)`. A passage's value is the average over its words. For example "important" appears 20 times per 10,000 words in AI text and 4 in human text (evidence +1.65); "three" appears 6 times in human text and 2 in AI text (−1.08).
- **Cross-fitting.** While learning, each study text is measured with a word table counted *without* that text's own cross-validation fold. If the table had counted the text, it would already know the text's label and the measurement would look better than it is.

## 3. Hypothesis testing

- **H₀:** human and AI means are equal. **H₁:** they differ. α = 5%.
- **Welch's t-test** `t = (M₁ − M₂) / √(s₁²/n₁ + s₂²/n₂)`: does not assume equal variances.
- **p-value:** the probability of a gap this big *if H₀ were true*. It is not the probability that H₀ is true.
- **Cohen's d** shows how big the gap is. With 20,603 passages, 18 of the 18 gaps are statistically significant after correction, yet only 1 is medium or large. Significance is cheap; size is what matters.
- **Holm correction.** 18 tests at 5% give about a 60% chance (1 − 0.95^18) of at least one false alarm, so p-values are adjusted for the number of tests.
- **Rank test (Mann–Whitney).** Does not assume a bell curve. For commas, Welch says 'different' but the rank test says 'not different': the means differ because of a few extreme passages, not because typical passages differ. Two tests disagreeing is information.
- **Does a gap point the same way everywhere?** Cohen's d computed again inside each kind of writing shows that **11 of the 18** measurements change sign between kinds (sentence length, sentence rhythm, word length, vocabulary variety, word surprise, contractions, first person, addressing the reader, formal connectives, questions and exclamations, commas). That is the reason a model with one bell curve per group cannot work here.

## 4. Bayes' theorem

Let **A** = "passage is AI", **F** = "a measurement is above a cut-off".

```
P(A | F) = P(F | A) · P(A) / P(F),     P(F) = P(F|A)·P(A) + P(F|not A)·P(not A)
```

For the measurement with the clearest gap, everyday-word evidence (cut-off 0.0024, the midpoint of the group means), on the study passages: P(F | A) = 0.599, P(F | not A) = 0.300, P(A) = 0.510 → P(F) = 0.453 → **P(A | F) = 0.675**. Counting directly ("AI passages above the cut-off ÷ all passages above it") gives 0.675: two routes, one answer. The proposal's own example gives 0.70 with the same function.

## 5. The score: boosted trees, explained by Shapley values

```
passage log-odds s   = sum of 300 small decision trees applied to the 18 measurements
text log-odds s̄      = average of s over the text's passages
calibrated log-odds  = 1.860 × s̄ + -0.043
P(AI | text)         = 1 / (1 + e^−calibrated)
```

A tree model's score is not a sum of one term per measurement, so each measurement's share is a **Shapley value** from game theory: start from a *typical passage* (the median of every measurement; its log-odds is the **baseline**, +0.303), switch the measurements to this passage's values one at a time in many random orders, and average what each one adds to the score. Each order is a path from the baseline to the passage's score, so **the shares always add up exactly**: baseline + all the evidence = the score. The Evidence Ledger on the page draws these shares as bars, and clicking a highlighted passage shows the evidence behind that passage alone.

Averaging the passages' log-odds (instead of adding them) means a long text is not automatically more extreme. With 3 or more passages the page also shows a **95% interval** `mean ± t(n−1)·SD/√n`.

### Worked example (the "ChatGPT answer" button on the page: 101 words, 2 passages)

| Step | This text | Human avg | AI avg | Evidence (log-odds) |
|---|---|---|---|---|
| A typical passage (baseline) | | | | +0.303 |
| Everyday-word evidence | 0.07 | -0.01 | 0.02 | **+1.574** |
| Commas | 8.34 | 5.25 | 5.06 | +0.365 |
| Word length | 4.93 | 4.94 | 5.13 | +0.176 |
| Sentence length | 20.67 | 23.53 | 24.74 | −0.147 |
| Sentence rhythm | 6.31 | 7.06 | 8.07 | −0.117 |
| Punctuation | 13.24 | 16.39 | 13.61 | +0.084 |
| the other 12 measurements | | | | +0.134 |
| **Total (raw log-odds)** | | | | **+2.371** (91.5% before calibration) |
| After calibration (1.860 × 2.371 + -0.043) | | | | +4.368 → **98.7%: "Likely AI-generated"** |

The two passages scored 94.2% and 99.7%. The same arithmetic for the "person's answer" button (98 words) gives raw −2.062, calibrated −3.879, **2.0%: "Likely human-written"**; the biggest pushes there are sentence rhythm (−0.78) and addressing the reader (−0.66).

## 6. Do the assumptions hold? (model comparison)

Three models, all scored by **5-fold cross-validation on whole study texts** (each text is predicted by a model that never saw it):

| | Naive Bayes | Full-covariance Gaussian | Boosted trees |
|---|---|---|---|
| Size | 73 parameters | 379 parameters | 300 trees, 5 levels deep |
| Cross-validated accuracy | 65.6% | 72.1% | **87.7%** |
| Cross-validated AUC | 0.801 | 0.842 | **0.949** |
| Cross-validated log-loss (lower is better) | 1.247 | 1.287 | **0.328** |
| AIC (lower is better) | 1,071,856 | **1,010,916** | not defined |
| BIC (lower is better) | 1,072,435 | **1,013,923** | not defined |

- **Independence.** Naive Bayes treats the measurements as independent, but they are correlated (the page shows the correlation grids). The full-covariance model keeps the correlations and fits better by AIC and BIC.
- **Flexibility.** Neither Gaussian model can express "this measurement means the opposite in another kind of writing". Trees can, and they reach 88%. AIC and BIC need a likelihood, which trees do not have, so the models are compared by cross-validation.
- **Distributions.** Naive Bayes models each measurement as normal. Log-normal, gamma and beta curves were also fitted and ranked by AIC with the **Kolmogorov–Smirnov distance**. A measurement that is zero in most passages (question marks, semicolons) has no smooth curve; the page says so instead of showing a fit that would be meaningless.

## 7. Calibration

**Platt scaling** fits `slope × log-odds + intercept` by maximum likelihood on **cross-validated whole-text scores** (so it is not graded on its own homework): slope **1.860**, intercept -0.043. On the test set it lowers log-loss from 0.336 to **0.293** and the expected calibration error from 0.092 to **0.011**: when the tool says 70%, about 70% of those texts really are AI. A slope above 1 means the raw scores were too timid: averaging passage log-odds pulls a text's score toward 0, and calibration stretches it back.

## 8. Evaluation on the 5,153 unseen texts

| Evaluation | Accuracy | AI caught (recall) | Human texts cleared | AUC (95% bootstrap interval) |
|---|---|---|---|---|
| All test texts (how the tool is used) | **87.5%** | 88.2% | 86.8% | **0.948** (0.942 to 0.954) |
| 17,526 equal-length single passages (40–60 words) | balanced **74.4%** | 77.4% | 71.3% | **0.822** (0.816 to 0.828) |

| All test texts | Said human | Said AI |
|---|---|---|
| **Really human** | 2,191 | **334** (false alarms) |
| **Really AI** | **311** (missed) | 2,317 |

- **AUC** is the chance a random AI text scores higher than a random human text (0.5 is guessing). The interval comes from a **bootstrap**: re-drawing the test set with replacement 1,000 times.
- **Per kind of writing** (the same test texts, split by kind), and again when the model **never studied that kind** (all word tables and the model learned again without it). 50% is a coin toss:

| Kind of writing | Texts | Accuracy | Balanced accuracy when studied | Balanced accuracy when never studied |
|---|---|---|---|---|
| Medical questions | 491 | 97.1% | 97.2% | 92.7% |
| Finance questions | 789 | 95.1% | 95.0% | 90.0% |
| News articles | 399 | 91.5% | 91.5% | 74.0% |
| Academic abstracts | 1,188 | 88.8% | 88.8% | 48.1% (AUC 0.46) |
| Casual Reddit explanations | 762 | 88.1% | 88.1% | 78.9% |
| Short stories | 400 | 85.8% | 85.8% | 51.0% |
| General questions | 403 | 79.7% | 81.3% | 62.6% |
| Computer-science wiki | 321 | 76.0% | 75.2% | 66.7% |
| Student essays | 400 | 70.5% | 70.5% | 51.5% |

- **The honest reading.** About 1 human text in 8 is wrongly flagged as AI overall, which is the costly mistake. The weakest kinds are student essays (70.5% balanced) and computer-science wiki (75.2%); human texts are cleared least often in student essays (48.0%), where formal human writing shares the measured habits of AI text. On a kind of writing the model never studied it averages **68.4%** (against 85.9% when each kind was studied), and for academic abstracts it is 48.1%, no better than a coin toss, with an AUC of 0.46, below 0.5, so the ranking is reversed: what marks AI in one kind of writing marks human in another. That is the sampling-bias cost, measured.
- **Permutation importance** (shuffle one measurement among the 17,526 test passages and see how far the AUC falls from 0.822): everyday-word evidence 0.095, word length 0.044, commas 0.040, sentence length 0.037, first person 0.031, word surprise 0.026.

## Limits

1. **9 kinds of writing.** Emails, chat messages and social posts are not in the study set, so scores for them deserve less trust, in both directions. More varied data, not a cleverer model, is the cure.
2. **The AI texts come from particular systems at particular times** (ChatGPT in late 2022; five models in 2024). Later models write differently, and AI text written in the first person, or edited by a person afterwards, is likely to be missed.
3. **Formal human writing is the easiest to flag by mistake.** Only 48.0% of human student essays are cleared, because formal prose shares the measured habits of AI text.
4. **Em dashes are deliberately not measured.** In the 2022 texts people used them more than ChatGPT did, so a model learns "em dash means human". Newer AI models are known for using them heavily, so that rule would now point the wrong way. The colon rate was dropped for a different reason: it points opposite ways in different kinds of writing.
5. Passages from one text are related to each other, so the confidence range of a long text is narrower than it should be.
6. Rewording AI text changes the measurements, so simple edits can fool a model like this (references [3] and [4] of the proposal).
7. **English only.** If fewer than 60% of a text's words are ones the model has counted (English text scores 82% to 100%, other languages and gibberish 0% to 36%), the text is not judged: the verdict is always "Can't tell", with a note.
8. The score is an estimate, never proof, and must not be used alone to accuse anyone.

## Common questions

**Why Welch's t-test?** The ordinary test assumes equal variances. AI passages are often steadier or more erratic, and Welch's test stays valid without that assumption.

**Why does the percentage of "unique words" need fixing?** The ratio unique ÷ total falls as a text grows, so on whole texts it measures length. Averaging it over fixed 20-word stretches removes that dependence (the correlation with length goes from −0.89 to −0.03).

**What is the difference between a p-value and the AI probability?** The p-value answers "how surprising is this gap if the groups were the same?" (about data). The AI probability answers "given this text, how likely is AI?" (about one text, using the model and a base rate).

**Why log-odds?** Likelihoods are tiny numbers that multiply; in logs they add, so each measurement becomes a readable bar and nothing underflows.

**Why average the passages instead of adding them?** Adding would make a longer text automatically more extreme, which brings length back in. Averaging keeps the score a property of the writing.

**Why not stay with Naive Bayes, the method in the proposal?** We did, first, and measured it: 65.6% against 87.7% for the boosted trees on the same texts. Naive Bayes is kept in the app as the baseline, as the model behind the Bayes' theorem chapter, and as the comparison. The price of the better model, a score that is not a plain sum, is paid with Shapley values.

**What is a Shapley value and why do the bars add up exactly?** It is the average extra score a measurement brings when measurements are added to a typical passage one at a time, over all orders. Every order is a path from the typical passage to this one, and a path's steps add up to the whole distance, so the shares of all measurements add up to it too.

**Why is the word table "cross-fitted"?** A table counted on a text would already know that text's label, and the measurement would look better than it is. Counting without the text's fold removes that leak, the same idea as cross-validation.

**Why did calibration matter?** A raw score is not a probability. Calibration makes "90%" mean about 90%, which is what a reader assumes (expected calibration error 0.092 → 0.011).

**Why does the model do well overall but only 48% on academic abstracts it has not studied?** Because what marks AI differs between kinds of writing (11 of 18 measurements flip). Once a kind is in the study set the tool handles it (89%); it is the unseen kind that fails. A sample describes only the population it was drawn from.

**Why remove formatting from the data?** Because a model will happily learn the easiest clue. If one class has `**bold**` and blank lines between paragraphs and the other does not, the model can score well without reading the writing, and that accuracy disappears on real text.

## Where each idea lives

Code paths are inside `backend/app/`.

| Idea | In the app | Code | Notebook stage |
|---|---|---|---|
| Passages, measurements | Statistics steps 1 and 2 | `features/passages.py`, `text_features.py`, `catalog.py`, `word_model.py` | 6 |
| Everyday-word evidence (Bayes on words) | Everyday words card, step 5 | `features/word_evidence.py`, `word_tables.py` | 6, 9 |
| Descriptive statistics | step 3 | `analysis/descriptive.py` | 7 |
| Welch, CI, Cohen's d, Holm | step 4 | `analysis/hypothesis.py`, `multiple_testing.py` | 8 |
| Bayes' theorem | step 5 | `analysis/bayes.py` | 9 |
| Naive Bayes, full-covariance model, AIC/BIC, fits | step 6 | `classifiers/naive_bayes.py`, `gaussian_qda.py`, `analysis/distributions.py` | 10 |
| Boosted trees, Shapley values | step 6, Evidence Ledger, passage explanations | `classifiers/boosted_trees.py` | 10, 12 |
| Calibration | step 7 | `evaluation/calibration.py` | 11 |
| Scoring, interval | verdict card | `inference/scoring.py` | 12 |
| Confusion matrix, ROC/AUC, bootstrap | step 7 | `evaluation/metrics.py` | 13 |
| Per kind and never-studied evaluation, permutation importance | step 7 | `training/holdout.py` | 14 |
| Cleaning the datasets | step 1 | `preprocessing/corpus.py` | 4 |
| CLT and power simulations | web API only | `analysis/simulation.py` | n/a |

Each function is tested against a hand-worked example or SciPy.
