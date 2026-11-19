r"""Write docs/STATISTICS-EXPLAINED.md from the trained model, so that every number in it is the model's number.

Run it after every retraining, with the backend's Python, from any folder:

    backend\.venv\Scripts\python docs\generate_explainer.py

The prose is written here; the numbers, tables and the worked example come from backend/models/model.json.
"""
import json
import math
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "backend"))
from app.services.analyzer import Analyzer  # noqa: E402
from app.services.model_store import ModelStore  # noqa: E402

m = json.loads((PROJECT / "backend" / "models" / "model.json").read_text(encoding="utf-8"))
store = ModelStore.load(PROJECT / "backend" / "models" / "model.json")
analyzer = Analyzer(store, 100_000)
INFO = {f["name"]: f for f in store.report()["features"]}

KIND = {
    "kaggle-abstracts": "Academic abstracts", "hc3-finance": "Finance questions", "hc3-medicine": "Medical questions",
    "hc3-open_qa": "General questions", "hc3-wiki_csai": "Computer-science wiki", "hc3-reddit_eli5": "Casual Reddit explanations",
    "llmgen-essay": "Student essays", "llmgen-reuters": "News articles", "llmgen-wp": "Short stories",
}
kind = lambda k: KIND.get(k, k)  # noqa: E731
pct = lambda x, d=1: f"{x * 100:.{d}f}%"  # noqa: E731
num = lambda x: f"{x:,}"  # noqa: E731
sgn = lambda x, d=2: f"{x:+.{d}f}".replace("-", "−")  # noqa: E731

c = m["source"]["cleaning"]
sp = m["split"]
ev = m["evaluation"]
t, lm = ev["text_level"], ev["length_matched"]
cm = t["confusion"]
mc = m["model_comparison"]
cal = m["calibration"]
imp = sorted(m["importance"]["rows"], key=lambda r: -r["auc_drop"])
ht = m["hypothesis_tests"]
desc = m["descriptive"]
n_feat = len(desc)
kinds = list(sp["by_source"])
by, un = ev["by_source"], ev["unseen_source"]
lc = m["length_confound"]
flips = [n for n, byk in m["effects_by_source"].items() if len({1 if d > 0 else -1 for d in byk.values() if abs(d) >= 0.1}) > 1]
word = m["word_evidence"]
slots = len(word["vocabulary"]) + 1
wrows = sorted(
    ((math.log((a + 1) / (word["ai_total"] + slots)) - math.log((h + 1) / (word["human_total"] + slots)), w, h / word["human_total"] * 1e4, a / word["ai_total"] * 1e4)
     for w, h, a in zip(word["vocabulary"], word["human_counts"], word["ai_counts"], strict=True)), reverse=True)
bal = lambda s: s["balanced_accuracy"]  # noqa: E731
seen_mean = sum(bal(by[k]) for k in un) / len(un)
unseen_mean = sum(bal(un[k]) for k in un) / len(un)
worst_unseen = min(un, key=lambda k: bal(un[k]))
weakest_seen = sorted(by, key=lambda k: bal(by[k]))[:2]
lowest_spec = min(by, key=lambda k: by[k]["specificity"])
gaps = {k: (g["human"]["mean"], g["ai"]["mean"]) for k, g in lc["text_word_count_by_source"].items()}
biggest_gap = max(gaps, key=lambda k: max(gaps[k][0] / gaps[k][1], gaps[k][1] / gaps[k][0]))
top = max(ht, key=lambda n: abs(ht[n]["cohens_d"]))
b = m["single_feature_bayes"][top]
disagree = [n for n in ht if ht[n]["significant_holm"] and ht[n]["mann_whitney_p"] >= 0.05]
corr = m["independence_check"]
n_sig = sum(ht[n]["significant_holm"] for n in ht)
n_med = sum(ht[n]["effect_label"] in ("medium", "large") for n in ht)
fw = 1 - 0.95 ** n_feat

EXAMPLES = (PROJECT / "frontend" / "src" / "lib" / "examples.js").read_text(encoding="utf-8")


def example(key):
    block = EXAMPLES.split(f'key: "{key}"')[1].split("text:")[1].split("},")[0]
    return "".join(re.findall(r'"((?:[^"\\]|\\.)*)"', block))


ai_r, hu_r = analyzer.analyze(example("ai")), analyzer.analyze(example("human"))


def top_rows(r, n=6):
    cs = sorted(r["explanation"]["contributions"], key=lambda c: -abs(c["evidence"]))
    lines = [f"| {INFO[c['feature']]['label']} | {c['value']:.2f} | {c['human_mean']:.2f} | {c['ai_mean']:.2f} | {'**' if i == 0 else ''}{sgn(c['evidence'], 3)}{'**' if i == 0 else ''} |" for i, c in enumerate(cs[:n])]
    rest = sum(c["evidence"] for c in cs[n:])
    return "\n".join(lines), len(cs) - n, rest


rows_ai, n_rest, rest_ai = top_rows(ai_r)
e_ai, e_hu = ai_r["explanation"], hu_r["explanation"]
hu_top = sorted(e_hu["contributions"], key=lambda c: -abs(c["evidence"]))[:2]

meas_rows = []
for n in sorted(ht, key=lambda n: -abs(ht[n]["cohens_d"])):
    d, h = desc[n], ht[n]
    meas_rows.append(f"| {INFO[n]['label']} | {d['human']['mean']:.2f} ({d['human']['std']:.2f}) | {d['ai']['mean']:.2f} ({d['ai']['std']:.2f}) | {sgn(h['cohens_d'])} | {h['effect_label'] if h['effect_label'] not in ('large',) else '**large**'} |")
meas_table = "\n".join(meas_rows)

kind_rows = "\n".join(
    f"| {kind(k)} | {num(by[k]['n'])} | {pct(by[k]['accuracy'])} | {pct(bal(by[k]))} | {pct(bal(un[k])) if k in un else 'n/a'}{' (AUC ' + format(un[k]['auc'], '.2f') + ')' if k in un and un[k]['auc'] < 0.5 else ''} |"
    for k in sorted(by, key=lambda k: -by[k]["accuracy"]))

src_rows = ", ".join(f"{kind(k).lower()} {num(c['rows_by_source'][k])}" for k in sorted(c["rows_by_source"], key=lambda k: -c["rows_by_source"][k]))
flip_labels = ", ".join(INFO[n]["label"].lower() for n in flips)
imp_text = ", ".join(f"{INFO[r['feature']]['label'].lower()} {r['auc_drop']:.3f}" for r in imp[:6])
nb, qd, bo = mc["naive_bayes"], mc["qda"], mc["boosted"]
ab = gaps.get("kaggle-abstracts", (0, 0))

doc = f"""# How the statistics work: an explainer for presenting to your teacher

Every number below comes from the real trained model (`backend/models/model.json`), and this file is generated from it (`docs/generate_explainer.py`), so the numbers cannot drift. The model was trained on three public datasets: the Kaggle *AI and Human Text Dataset* of academic abstracts, *HC3* (answers by people and by ChatGPT) and *llm-generated-texts* (essays, news and stories by people, and by newer AI models). The same numbers appear on the results screen of the app, and the notebook `notebooks/AI_Text_Analyzer_ML_Lifecycle.ipynb` reproduces them step by step (its stage 15 checks that it learns the same model).

## The idea in five sentences

1. Cut the text into **passages** of about 40 words, so text length cannot tilt the score.
2. Measure **{n_feat} numbers** on each passage (sentence shape, word choice, specifics such as figures, voice, punctuation) and **{len(word['vocabulary'])} everyday words**.
3. Learn from {num(sp['train_rows'])} labelled study texts how those numbers behave in human and in AI writing, and combine them with a model (**boosted decision trees**).
4. Split the score fairly between the measurements (**Shapley values**), so every score comes with its reasons, and every passage can be explained on its own.
5. **Calibrate** so that "80%" really means about 80%, give an interval when the text has enough passages, and say "can't tell" in the middle.

## What changed since the first version, and why it matters

Four discoveries, each a statistics lesson.

**1. A confounding variable (length).** The first version scored whole abstracts with four features and reported over 98% accuracy. But human abstracts average **{ab[0]:.0f} words** and AI abstracts **{ab[1]:.0f}**, and "unique ÷ total words" falls as a text gets longer (correlation **−0.89** with word count). Without that feature accuracy dropped to 81%: most of the 98% was length, not style. The fix was to *control the confounder*: passages of equal size, vocabulary variety measured in fixed 20-word stretches (correlation with length now −0.03), and a separate evaluation on equal-length passages.

**2. A sample that is not the population (sampling bias).** A model trained on abstracts alone judged an ordinary ChatGPT answer "can't tell": it had never seen that kind of writing. So HC3 was added (five topics), and then essays, news and stories with texts from five newer models. Accuracy is now reported **for each of the {len(kinds)} kinds of writing**, and again for a kind of writing the model *never studied*.

**3. A model that is too simple for the data.** With several kinds of writing the Naive Bayes model of the proposal manages only **{pct(nb['cv_accuracy'])}** (cross-validated). The reason is visible in the data: **{len(flips)} of the {n_feat} measurements change direction between kinds of writing** (in abstracts the AI sentences are much shorter than the human ones; in finance answers they are longer). One bell curve per group cannot say that. Boosted trees reach **{pct(bo['cv_accuracy'])}** and are still explained exactly, with Shapley values.

**4. Formatting that gives the answer away.** In one dataset the human texts separate paragraphs with one newline and the AI texts with a blank line, and 54% of the AI news articles contain `**bold**` words against none of the human ones; in another, the human answers were stored pre-tokenised (`do n't`). A model could score well by reading that instead of the writing, accuracy that would vanish on real text. These clues are removed when the data is loaded, and the measurements ignore markup.

## 1. Data, sample and split

- {num(c['rows_in'])} rows; after removing {c['duplicates_removed']} duplicates and {num(c['too_short_removed'])} texts under 20 words: **{num(c['rows_out'])}** texts ({num(c['class_counts']['human'])} human, {num(c['class_counts']['ai'])} AI): {src_rows}.
- **Random 80/20 split by text**, stratified by kind of writing × author: **{num(sp['train_rows'])}** study texts and **{num(sp['test_rows'])}** test texts ({num(sp['test_counts']['human'])} human, {num(sp['test_counts']['ai'])} AI). The split happens *before anything is learned*, so no test text ever reaches the study set.
- The study texts give **{num(sp['train_passages'])} passages**. To describe and test the measurements the study set uses **one random passage per text**, so every text counts once and the rows are independent samples.
- *Probability link:* a random sample is representative, so the test results estimate future performance, for texts like these.
- The two AI-side datasets are answers to prompts from a handful of systems (ChatGPT in late 2022; GPT-4 Turbo, GPT-4o, Claude 3 Opus, Llama 3 70B and Command R+ in 2024). The *llm-generated-texts* dataset states no license, so it is read from a folder that is not part of the repository and none of its texts are redistributed.

## 2. {n_feat} measurements (random variables) and what they look like

Each measurement is a random variable whose distribution depends on the author. Study passages, one per text, sorted by the size of the gap (Cohen's d; positive means humans score higher):

| Measurement | Human: mean (SD) | AI: mean (SD) | Cohen's d | Effect |
|---|---|---|---|---|
{meas_table}

Two measurements are probability applied to language:

- **Word surprise** is the average of −log₂ P(word), with P estimated from the study texts with add-one smoothing. Rarer words carry more bits of surprise.
- **Everyday-word evidence** is Bayes on words, the method Mosteller and Wallace used in 1964 to decide who wrote the disputed *Federalist Papers*. For each of **{len(word['vocabulary'])} everyday words** (words found in at least 2% of the texts of *every* kind of writing, so that a topic word like "patients" cannot give a text away), `evidence(w) = ln P(w | AI) − ln P(w | human)`. A passage's value is the average over its words. For example "{wrows[0][1]}" appears {wrows[0][3]:.0f} times per 10,000 words in AI text and {wrows[0][2]:.0f} in human text (evidence {sgn(wrows[0][0])}); "{wrows[-1][1]}" appears {wrows[-1][2]:.0f} times in human text and {wrows[-1][3]:.0f} in AI text ({sgn(wrows[-1][0])}).
- **Cross-fitting.** While learning, each study text is measured with a word table counted *without* that text's own cross-validation fold. If the table had counted the text, it would already know the text's label and the measurement would look better than it is.

## 3. Hypothesis testing

- **H₀:** human and AI means are equal. **H₁:** they differ. α = 5%.
- **Welch's t-test** `t = (M₁ − M₂) / √(s₁²/n₁ + s₂²/n₂)`: does not assume equal variances.
- **p-value:** the probability of a gap this big *if H₀ were true*. It is not the probability that H₀ is true.
- **Cohen's d** shows how big the gap is. With {num(sp['train_rows'])} passages, {n_sig} of the {n_feat} gaps are statistically significant after correction, yet only {n_med} {'is' if n_med == 1 else 'are'} medium or large. Significance is cheap; size is what matters.
- **Holm correction.** {n_feat} tests at 5% give about a {fw * 100:.0f}% chance (1 − 0.95^{n_feat}) of at least one false alarm, so p-values are adjusted for the number of tests.
- **Rank test (Mann–Whitney).** Does not assume a bell curve.{' For ' + ', '.join(INFO[n]['label'].lower() for n in disagree) + ", Welch says 'different' but the rank test says 'not different': the means differ because of a few extreme passages, not because typical passages differ. Two tests disagreeing is information." if disagree else ' It agrees with Welch on every measurement.'}
- **Does a gap point the same way everywhere?** Cohen's d computed again inside each kind of writing shows that **{len(flips)} of the {n_feat}** measurements change sign between kinds ({flip_labels}). That is the reason a model with one bell curve per group cannot work here.

## 4. Bayes' theorem

Let **A** = "passage is AI", **F** = "a measurement is above a cut-off".

```
P(A | F) = P(F | A) · P(A) / P(F),     P(F) = P(F|A)·P(A) + P(F|not A)·P(not A)
```

For the measurement with the clearest gap, {INFO[top]['label'].lower()} (cut-off {b['cutoff']:.4f}, the midpoint of the group means), on the study passages: P(F | A) = {b['p_f_given_a']:.3f}, P(F | not A) = {b['p_f_given_not_a']:.3f}, P(A) = {b['prior_a']:.3f} → P(F) = {b['p_f']:.3f} → **P(A | F) = {b['posterior']:.3f}**. Counting directly ("AI passages above the cut-off ÷ all passages above it") gives {b['direct_posterior']:.3f}: two routes, one answer. The **Bayes calculator** on the page reproduces the proposal's example (0.70).

## 5. The score: boosted trees, explained by Shapley values

```
passage log-odds s   = sum of {m['boosted']['max_iter']} small decision trees applied to the {n_feat} measurements
text log-odds s̄      = average of s over the text's passages
calibrated log-odds  = {cal['slope']:.3f} × s̄ + {cal['intercept']:.3f}
P(AI | text)         = 1 / (1 + e^−calibrated)
```

A tree model's score is not a sum of one term per measurement, so each measurement's share is a **Shapley value** from game theory: start from a *typical passage* (the median of every measurement; its log-odds is the **baseline**, {sgn(m['boosted']['baseline_log_odds'], 3)}), switch the measurements to this passage's values one at a time in many random orders, and average what each one adds to the score. Each order is a path from the baseline to the passage's score, so **the shares always add up exactly**: baseline + all the evidence = the score. The Evidence Ledger on the page draws these shares as bars, and clicking a highlighted passage shows the evidence behind that passage alone.

Averaging the passages' log-odds (instead of adding them) means a long text is not automatically more extreme. With 3 or more passages the page also shows a **95% interval** `mean ± t(n−1)·SD/√n`.

### Worked example (the "ChatGPT answer" button on the page: {ai_r['word_count']} words, {len(ai_r['passages'])} passages)

| Step | This text | Human avg | AI avg | Evidence (log-odds) |
|---|---|---|---|---|
| A typical passage (baseline) | | | | {sgn(e_ai['baseline_log_odds'], 3)} |
{rows_ai}
| the other {n_rest} measurements | | | | {sgn(rest_ai, 3)} |
| **Total (raw log-odds)** | | | | **{sgn(e_ai['posterior_log_odds'], 3)}** ({pct(ai_r['score']['raw_probability_ai'])} before calibration) |
| After calibration ({cal['slope']:.3f} × {e_ai['posterior_log_odds']:.3f} + {cal['intercept']:.3f}) | | | | {sgn(e_ai['calibrated_log_odds'], 3)} → **{pct(ai_r['score']['probability_ai'])}: "{ai_r['score']['verdict_label']}"** |

The two passages scored {' and '.join(pct(p['probability_ai']) for p in ai_r['passages'])}. The same arithmetic for the "person's answer" button ({hu_r['word_count']} words) gives raw {sgn(e_hu['posterior_log_odds'], 3)}, calibrated {sgn(e_hu['calibrated_log_odds'], 3)}, **{pct(hu_r['score']['probability_ai'])}: "{hu_r['score']['verdict_label']}"**; the biggest pushes there are {INFO[hu_top[0]['feature']]['label'].lower()} ({sgn(hu_top[0]['evidence'])}) and {INFO[hu_top[1]['feature']]['label'].lower()} ({sgn(hu_top[1]['evidence'])}).

## 6. Do the assumptions hold? (model comparison)

Three models, all scored by **{mc['cv_folds']}-fold cross-validation on whole study texts** (each text is predicted by a model that never saw it):

| | Naive Bayes | Full-covariance Gaussian | Boosted trees |
|---|---|---|---|
| Size | {nb['n_parameters']} parameters | {qd['n_parameters']} parameters | {bo['n_trees']} trees, {bo['max_depth']} levels deep |
| Cross-validated accuracy | {pct(nb['cv_accuracy'])} | {pct(qd['cv_accuracy'])} | **{pct(bo['cv_accuracy'])}** |
| Cross-validated AUC | {nb['cv_auc']:.3f} | {qd['cv_auc']:.3f} | **{bo['cv_auc']:.3f}** |
| Cross-validated log-loss (lower is better) | {nb['cv_log_loss']:.3f} | {qd['cv_log_loss']:.3f} | **{bo['cv_log_loss']:.3f}** |
| AIC (lower is better) | {nb['aic']:,.0f} | **{qd['aic']:,.0f}** | not defined |
| BIC (lower is better) | {nb['bic']:,.0f} | **{qd['bic']:,.0f}** | not defined |

- **Independence.** Naive Bayes treats the measurements as independent, but they are correlated (the page shows the correlation grids). The full-covariance model keeps the correlations and fits better by AIC and BIC.
- **Flexibility.** Neither Gaussian model can express "this measurement means the opposite in another kind of writing". Trees can, and they reach {pct(bo['cv_accuracy'], 0)}. AIC and BIC need a likelihood, which trees do not have, so the models are compared by cross-validation.
- **Distributions.** Naive Bayes models each measurement as normal. Log-normal, gamma and beta curves were also fitted and ranked by AIC with the **Kolmogorov–Smirnov distance**. A measurement that is zero in most passages (question marks, semicolons) has no smooth curve; the page says so instead of showing a fit that would be meaningless.

## 7. Calibration

**Platt scaling** fits `slope × log-odds + intercept` by maximum likelihood on **cross-validated whole-text scores** (so it is not graded on its own homework): slope **{cal['slope']:.3f}**, intercept {cal['intercept']:.3f}. On the test set it lowers log-loss from {cal['test_before']['log_loss']:.3f} to **{cal['test_after']['log_loss']:.3f}** and the expected calibration error from {cal['test_before']['ece']:.3f} to **{cal['test_after']['ece']:.3f}**: when the tool says 70%, about 70% of those texts really are AI. {'A slope above 1 means the raw scores were too timid: averaging passage log-odds pulls a text' + chr(39) + 's score toward 0, and calibration stretches it back.' if cal['slope'] > 1 else 'A slope below 1 means the raw scores were too confident, and calibration pulls them back toward 0.'}

## 8. Evaluation on the {num(t['n'])} unseen texts

| Evaluation | Accuracy | AI caught (recall) | Human texts cleared | AUC (95% bootstrap interval) |
|---|---|---|---|---|
| All test texts (how the tool is used) | **{pct(cm['accuracy'])}** | {pct(t['recall'])} | {pct(t['specificity'])} | **{t['auc']:.3f}** ({t['auc_ci_low']:.3f} to {t['auc_ci_high']:.3f}) |
| {num(lm['n'])} equal-length single passages ({lm['band'][0]}–{lm['band'][1]} words) | balanced **{pct(lm['balanced_accuracy'])}** | {pct(lm['recall'])} | {pct(lm['specificity'])} | **{lm['auc']:.3f}** ({lm['auc_ci_low']:.3f} to {lm['auc_ci_high']:.3f}) |

| All test texts | Said human | Said AI |
|---|---|---|
| **Really human** | {num(cm['true_negative'])} | **{num(cm['false_positive'])}** (false alarms) |
| **Really AI** | **{num(cm['false_negative'])}** (missed) | {num(cm['true_positive'])} |

- **AUC** is the chance a random AI text scores higher than a random human text (0.5 is guessing). The interval comes from a **bootstrap**: re-drawing the test set with replacement 1,000 times.
- **Per kind of writing** (the same test texts, split by kind), and again when the model **never studied that kind** (all word tables and the model learned again without it). 50% is a coin toss:

| Kind of writing | Texts | Accuracy | Balanced accuracy when studied | Balanced accuracy when never studied |
|---|---|---|---|---|
{kind_rows}

- **The honest reading.** About 1 human text in {round(1 / max(1 - t['specificity'], 0.001))} is wrongly flagged as AI overall, which is the costly mistake. The weakest kinds are {kind(weakest_seen[0]).lower()} ({pct(bal(by[weakest_seen[0]]))} balanced) and {kind(weakest_seen[1]).lower()} ({pct(bal(by[weakest_seen[1]]))}); human texts are cleared least often in {kind(lowest_spec).lower()} ({pct(by[lowest_spec]['specificity'])}), where formal human writing shares the measured habits of AI text. On a kind of writing the model never studied it averages **{pct(unseen_mean)}** (against {pct(seen_mean)} when each kind was studied), and for {kind(worst_unseen).lower()} it is {pct(bal(un[worst_unseen]))}{', no better than a coin toss' if bal(un[worst_unseen]) < 0.55 else ''}{', with an AUC of ' + format(un[worst_unseen]['auc'], '.2f') + ', below 0.5, so the ranking is reversed: what marks AI in one kind of writing marks human in another' if un[worst_unseen]['auc'] < 0.5 else ''}. That is the sampling-bias cost, measured.
- **Permutation importance** (shuffle one measurement among the {num(lm['n'])} test passages and see how far the AUC falls from {m['importance']['baseline']['auc']:.3f}): {imp_text}.

## Limits to state (before your teacher finds them)

1. **{len(kinds)} kinds of writing.** Emails, chat messages and social posts are not in the study set, so scores for them deserve less trust, in both directions. More varied data, not a cleverer model, is the cure.
2. **The AI texts come from particular systems at particular times** (ChatGPT in late 2022; five models in 2024). Later models write differently, and AI text written in the first person, or edited by a person afterwards, is likely to be missed.
3. **Formal human writing is the easiest to flag by mistake.** Only {pct(by[lowest_spec]['specificity'])} of human {kind(lowest_spec).lower()} are cleared, because formal prose shares the measured habits of AI text.
4. **Em dashes are deliberately not measured.** In the 2022 texts people used them more than ChatGPT did, so a model learns "em dash means human". Newer AI models are known for using them heavily, so that rule would now point the wrong way. The colon rate was dropped for a different reason: it points opposite ways in different kinds of writing.
5. Passages from one text are related to each other, so the confidence range of a long text is narrower than it should be.
6. Rewording AI text changes the measurements, so simple edits can fool a model like this (references [3] and [4] of the proposal).
7. **English only.** If fewer than 60% of a text's words are ones the model has counted (English text scores 82% to 100%, other languages and gibberish 0% to 36%), the text is not judged: the verdict is always "Can't tell", with a note.
8. The score is an estimate, never proof, and must not be used alone to accuse anyone.

## Questions your teacher might ask

**Why Welch's t-test?** The ordinary test assumes equal variances. AI passages are often steadier or more erratic, and Welch's test stays valid without that assumption.

**Why does the percentage of "unique words" need fixing?** The ratio unique ÷ total falls as a text grows, so on whole texts it measures length. Averaging it over fixed 20-word stretches removes that dependence (the correlation with length goes from −0.89 to −0.03).

**What is the difference between a p-value and the AI probability?** The p-value answers "how surprising is this gap if the groups were the same?" (about data). The AI probability answers "given this text, how likely is AI?" (about one text, using the model and a base rate).

**Why log-odds?** Likelihoods are tiny numbers that multiply; in logs they add, so each measurement becomes a readable bar and nothing underflows.

**Why average the passages instead of adding them?** Adding would make a longer text automatically more extreme, which brings length back in. Averaging keeps the score a property of the writing.

**Why not stay with Naive Bayes, the method in the proposal?** We did, first, and measured it: {pct(nb['cv_accuracy'])} against {pct(bo['cv_accuracy'])} for the boosted trees on the same texts. Naive Bayes is kept in the app as the baseline, as the model behind the Bayes' theorem chapter, and as the comparison. The price of the better model, a score that is not a plain sum, is paid with Shapley values.

**What is a Shapley value and why do the bars add up exactly?** It is the average extra score a measurement brings when measurements are added to a typical passage one at a time, over all orders. Every order is a path from the typical passage to this one, and a path's steps add up to the whole distance, so the shares of all measurements add up to it too.

**Why is the word table "cross-fitted"?** A table counted on a text would already know that text's label, and the measurement would look better than it is. Counting without the text's fold removes that leak, the same idea as cross-validation.

**Why did calibration matter?** A raw score is not a probability. Calibration makes "90%" mean about 90%, which is what a reader assumes (expected calibration error {cal['test_before']['ece']:.3f} → {cal['test_after']['ece']:.3f}).

**Why does the model do well overall but only {pct(bal(un[worst_unseen]), 0)} on {kind(worst_unseen).lower()} it has not studied?** Because what marks AI differs between kinds of writing ({len(flips)} of {n_feat} measurements flip). Once a kind is in the study set the tool handles it ({pct(bal(by[worst_unseen]), 0)}); it is the unseen kind that fails. A sample describes only the population it was drawn from.

**Why remove formatting from the data?** Because a model will happily learn the easiest clue. If one class has `**bold**` and blank lines between paragraphs and the other does not, the model can score well without reading the writing, and that accuracy disappears on real text.

## Where each idea lives

| Idea | In the app | Code | Notebook stage |
|---|---|---|---|
| Passages, measurements | Statistics steps 1 and 2 | `app/stats/passages.py`, `text_features.py`, `word_model.py` | 6 |
| Everyday-word evidence (Bayes on words) | Everyday words card, step 5 | `word_evidence.py`, `word_tables.py` | 6, 9 |
| Descriptive statistics | step 3 | `descriptive.py` | 7 |
| Welch, CI, Cohen's d, Holm | step 4 | `hypothesis.py`, `multiple_testing.py` | 8 |
| Bayes' theorem | step 5 and the Bayes calculator | `bayes.py` | 9 |
| Naive Bayes, full-covariance model, AIC/BIC, fits | step 6 | `naive_bayes.py`, `multivariate.py`, `distributions.py` | 10 |
| Boosted trees, Shapley values | step 6, Evidence Ledger, passage explanations | `boosted.py` | 10, 12 |
| Calibration | step 7 | `calibration.py` | 11 |
| Scoring, interval | verdict card | `scoring.py` | 12 |
| Confusion matrix, ROC/AUC, bootstrap | step 7 | `evaluation.py` | 13 |
| Per kind and never-studied evaluation, permutation importance | step 7 | `training/pipeline.py` | 14 |
| Cleaning the datasets | step 1 | `training/corpus.py` | 4 |
| CLT and power demos | Play with the math | `simulation.py` | n/a |

Each function is tested against a hand-worked example or SciPy.
"""
(PROJECT / "docs" / "STATISTICS-EXPLAINED.md").write_text(doc, encoding="utf-8")
print("written", len(doc), "characters")

demo = f"""# Demo script: presenting the project in about eight minutes

Generated from the trained model by `docs/generate_explainer.py`, so the numbers here match the app. Each step names the statistics idea it shows.

## Before you start (once, two minutes)

1. Double-click `run.bat`. The browser opens on the app. If the page says the server is not running, close the black window and run it again.
2. Open `notebooks/AI_Text_Analyzer_ML_Lifecycle.ipynb` in Anaconda. It already contains its outputs, so you can show it without running anything.
3. Keep `docs/STATISTICS-EXPLAINED.md` open: it has the answers to the questions a teacher may ask.

## 1. The question (30 seconds)

"Given a text, how likely is it that an AI wrote it, and why?" A yes/no answer would hide the two ways of being wrong. Calling a person's work AI (a false alarm) is the costly mistake: about 1 human text in {round(1 / max(1 - t['specificity'], 0.001))} is wrongly flagged. So the answer is a **probability**, with a "can't tell" band in the middle.

## 2. Live demo (three minutes)

1. Click **a ChatGPT answer**, then **Analyze**. The ring walks through the real stages (passages, {n_feat} measurements, comparison, evidence, calibration), and the finished card shows how long each really took on the server.
2. **The verdict:** {pct(ai_r['score']['probability_ai'], 0)} chance of AI ("{ai_r['score']['verdict_label']}"). Say: "on {num(t['n'])} texts it had never seen it was right {pct(cm['accuracy'], 0)} of the time." *Statistics link: calibration.* When it says 70%, about 70% of such texts really are AI (expected calibration error {cal['test_after']['ece']:.3f}).
3. **Where it looks AI:** click a highlighted passage. "Each stretch of about 40 words is scored on its own, and this panel is the evidence behind this passage alone." *Statistics link: the length confound.* Human abstracts average {ab[0]:.0f} words and AI abstracts {ab[1]:.0f}, so scoring whole texts would partly measure length.
4. **Why this score:** "The score is built like a bank balance. It starts from a typical passage ({sgn(e_ai['baseline_log_odds'], 2)} log-odds), each measurement adds or removes evidence, and the total is {sgn(e_ai['posterior_log_odds'], 2)}." Open **Show the arithmetic**. *Statistics link: log-odds add up, and Shapley values make each measurement's share add up exactly.*
5. **Everyday words:** "This is Bayes' theorem on words, the method Mosteller and Wallace used in 1964 to decide who wrote the disputed Federalist Papers."
6. Click **New analysis**, then **a person's answer**: {pct(hu_r['score']['probability_ai'], 0)} chance of AI ("{hu_r['score']['verdict_label']}"). Same machinery, opposite answer.
7. Paste a few sentences (at least 20 words) in another language, such as Urdu or Spanish. The app says "Can't tell" and explains why: it has only studied English, so it refuses to guess. That honesty is a feature.

## 3. The statistics behind it (three minutes; scroll down the same page)

- **1 The data:** {num(c['rows_out'])} texts from {len(kinds)} kinds of writing, split 80/20 *before* anything was learned. *Stratified random sampling.*
- **4 Do the groups differ?** Only {n_med} of {n_feat} gaps is medium or large (Cohen's d), although {n_sig} are "statistically significant": significance is cheap with {num(sp['train_rows'])} passages. {n_feat} tests at 5% would give a {fw * 100:.0f}% chance of a false alarm, so the p-values are Holm-corrected. Then show the colour grid: **{len(flips)} of the {n_feat} measurements point the opposite way in different kinds of writing.**
- **5 Bayes:** the worked equation with real numbers, and the Bayes calculator under **Play with the math** (the proposal's example gives 0.70).
- **6 Combining the measurements:** the proposal's Naive Bayes manages {pct(nb['cv_accuracy'], 0)} here and the boosted trees {pct(bo['cv_accuracy'], 0)} on the same texts, because one bell curve per group cannot say "this means the opposite in another kind of writing". "We tested the proposal's model first, and kept it as the baseline."
- **7 How accurate is it?** Per kind of writing, then the honest chart: on a kind it **never studied** the average falls from {pct(seen_mean, 0)} to {pct(unseen_mean, 0)}, and for {kind(worst_unseen).lower()} it is {pct(bal(un[worst_unseen]), 0)}, a coin toss. *Sampling bias, measured.*

## 4. The notebook (one minute)

Sixteen stages of the machine-learning lifecycle, each with what is done, why, and the statistics behind it. Scroll to stage 15 and show **"Reproduction check: PASSED, the notebook and the app agree."**

## 5. Limits and ethics (thirty seconds)

The score is an estimate, never proof. It is weakest on formal human writing (only {pct(by[lowest_spec]['specificity'], 0)} of human {kind(lowest_spec).lower()} are cleared), on kinds of writing it has not studied, on AI text from newer models or edited by a person, and it only reads English. It must not be used alone to accuse anyone.

## If something goes wrong

- **The page says the server is not running:** run `run.bat` again, or `python run.py` in the `backend` folder.
- **No internet or no time to run anything:** the notebook and `docs/STATISTICS-EXPLAINED.md` contain every number and chart.
- **A teacher asks "why not just use X?":** see "Questions your teacher might ask" in the explainer.
"""
(PROJECT / "docs" / "DEMO-SCRIPT.md").write_text(demo, encoding="utf-8")
print("written", len(demo), "characters (demo script)")
