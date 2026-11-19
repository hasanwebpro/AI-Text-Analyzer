# Demo script: presenting the project in about eight minutes

Generated from the trained model by `docs/generate_explainer.py`, so the numbers here match the app. Each step names the statistics idea it shows.

## Before you start (once, two minutes)

1. Double-click `run.bat`. The browser opens on the app. If the page says the server is not running, close the black window and run it again.
2. Open `notebooks/AI_Text_Analyzer_ML_Lifecycle.ipynb` in Anaconda. It already contains its outputs, so you can show it without running anything.
3. Keep `docs/STATISTICS-EXPLAINED.md` open: it has the answers to the questions a teacher may ask.

## 1. The question (30 seconds)

"Given a text, how likely is it that an AI wrote it, and why?" A yes/no answer would hide the two ways of being wrong. Calling a person's work AI (a false alarm) is the costly mistake: about 1 human text in 8 is wrongly flagged. So the answer is a **probability**, with a "can't tell" band in the middle.

## 2. Live demo (three minutes)

1. Click **a ChatGPT answer**, then **Analyze**. The ring walks through the real stages (passages, 18 measurements, comparison, evidence, calibration), and the finished card shows how long each really took on the server.
2. **The verdict:** 99% chance of AI ("Likely AI-generated"). Say: "on 5,153 texts it had never seen it was right 87% of the time." *Statistics link: calibration.* When it says 70%, about 70% of such texts really are AI (expected calibration error 0.011).
3. **Where it looks AI:** click a highlighted passage. "Each stretch of about 40 words is scored on its own, and this panel is the evidence behind this passage alone." *Statistics link: the length confound.* Human abstracts average 285 words and AI abstracts 47, so scoring whole texts would partly measure length.
4. **Why this score:** "The score is built like a bank balance. It starts from a typical passage (+0.30 log-odds), each measurement adds or removes evidence, and the total is +2.37." Open **Show the arithmetic**. *Statistics link: log-odds add up, and Shapley values make each measurement's share add up exactly.*
5. **Everyday words:** "This is Bayes' theorem on words, the method Mosteller and Wallace used in 1964 to decide who wrote the disputed Federalist Papers."
6. Click **New analysis**, then **a person's answer**: 2% chance of AI ("Likely human-written"). Same machinery, opposite answer.
7. Paste a few sentences (at least 20 words) in another language, such as Urdu or Spanish. The app says "Can't tell" and explains why: it has only studied English, so it refuses to guess. That honesty is a feature.

## 3. The statistics behind it (three minutes; scroll down the same page)

- **1 The data:** 25,756 texts from 9 kinds of writing, split 80/20 *before* anything was learned. *Stratified random sampling.*
- **4 Do the groups differ?** Only 1 of 18 gaps is medium or large (Cohen's d), although 18 are "statistically significant": significance is cheap with 20,603 passages. 18 tests at 5% would give a 60% chance of a false alarm, so the p-values are Holm-corrected. Then show the colour grid: **11 of the 18 measurements point the opposite way in different kinds of writing.**
- **5 Bayes:** the worked equation with real numbers, and the Bayes calculator under **Play with the math** (the proposal's example gives 0.70).
- **6 Combining the measurements:** the proposal's Naive Bayes manages 66% here and the boosted trees 88% on the same texts, because one bell curve per group cannot say "this means the opposite in another kind of writing". "We tested the proposal's model first, and kept it as the baseline."
- **7 How accurate is it?** Per kind of writing, then the honest chart: on a kind it **never studied** the average falls from 86% to 68%, and for academic abstracts it is 48%, a coin toss. *Sampling bias, measured.*

## 4. The notebook (one minute)

Sixteen stages of the machine-learning lifecycle, each with what is done, why, and the statistics behind it. Scroll to stage 15 and show **"Reproduction check: PASSED, the notebook and the app agree."**

## 5. Limits and ethics (thirty seconds)

The score is an estimate, never proof. It is weakest on formal human writing (only 48% of human student essays are cleared), on kinds of writing it has not studied, on AI text from newer models or edited by a person, and it only reads English. It must not be used alone to accuse anyone.

## If something goes wrong

- **The page says the server is not running:** run `run.bat` again, or `python run.py` in the `backend` folder.
- **No internet or no time to run anything:** the notebook and `docs/STATISTICS-EXPLAINED.md` contain every number and chart.
- **A teacher asks "why not just use X?":** see "Questions your teacher might ask" in the explainer.
