"""Write the project's IEEE-style research report as a .docx, with every number read from the trained model.

Run from the project root, after make_figures.py:
    backend\\.venv\\Scripts\\python docs\\report\\build_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "backend"))

from app.evaluation.metrics import wilson_interval  # noqa: E402
from ieee_docx import Citations, Paper, bar, frac, func, hat, mr, paren, sqrt, sub, subsup, sup, total  # noqa: E402

FIGURES = HERE / "figures"
OUTPUT = HERE / "AI_Text_Analyzer_IEEE_Report.docx"
TITLE = "AI Text Analyzer: A Human-vs-AI Writing Score Generator Using Probability and Statistics"
AUTHOR = "Syed Hassan Bukhari"
# The team, in the order printed: (name, roll number). None leaves a grey click-to-type slot in the Word file; fill the
# names in here (and rebuild) or type them straight into the document.
TEAM: list[tuple[str | None, str | None]] = [(AUTHOR, "23FA-040-SE"), (None, None), (None, None), (None, None), (None, None)]
# GitHub link printed in the Implementation subsection; None leaves it out.
REPOSITORY_URL: str | None = "https://github.com/hasanwebpro/AI-Text-Analyzer"

KINDS = ("kaggle-abstracts", "hc3-finance", "hc3-medicine", "hc3-open_qa", "hc3-reddit_eli5", "hc3-wiki_csai",
         "llmgen-essay", "llmgen-reuters", "llmgen-wp")
KIND_NAMES = {
    "kaggle-abstracts": "Abstracts", "hc3-finance": "Finance Q&A", "hc3-medicine": "Medical Q&A", "hc3-open_qa": "Open Q&A",
    "hc3-reddit_eli5": "Reddit ELI5", "hc3-wiki_csai": "CS wiki", "llmgen-essay": "Essays", "llmgen-reuters": "News",
    "llmgen-wp": "Stories",
}

REFERENCES = {
    "weberwulff": "D. Weber-Wulff *et al.*, “Testing of detection tools for AI-generated text,” *Int. J. Educ. Integrity*, vol. 19, art. no. 26, 2023.",
    "liang": "W. Liang, M. Yuksekgonul, Y. Mao, E. Wu, and J. Zou, “GPT detectors are biased against non-native English writers,” *Patterns*, vol. 4, no. 7, art. no. 100779, 2023.",
    "sadasivan": "V. S. Sadasivan, A. Kumar, S. Balasubramanian, W. Wang, and S. Feizi, “Can AI-generated text be reliably detected? Stress testing AI text detectors under various attacks,” *Trans. Mach. Learn. Res.*, 2025. [Online]. Available: https://arxiv.org/abs/2303.11156",
    "gltr": "S. Gehrmann, H. Strobelt, and A. Rush, “GLTR: Statistical detection and visualization of generated text,” in *Proc. 57th Annu. Meeting Assoc. Comput. Linguistics: Syst. Demonstrations*, 2019, pp. 111–116.",
    "detectgpt": "E. Mitchell, Y. Lee, A. Khazatsky, C. D. Manning, and C. Finn, “DetectGPT: Zero-shot machine-generated text detection using probability curvature,” in *Proc. 40th Int. Conf. Mach. Learn.*, vol. 202, 2023, pp. 24950–24962.",
    "fastdetectgpt": "G. Bao, Y. Zhao, Z. Teng, L. Yang, and Y. Zhang, “Fast-DetectGPT: Efficient zero-shot detection of machine-generated text via conditional probability curvature,” in *Proc. 12th Int. Conf. Learn. Representations*, 2024. [Online]. Available: https://arxiv.org/abs/2310.05130",
    "ghostbuster": "V. Verma, E. Fleisig, N. Tomlin, and D. Klein, “Ghostbuster: Detecting text ghostwritten by large language models,” in *Proc. 2024 Conf. North Amer. Chapter Assoc. Comput. Linguistics (Vol. 1: Long Papers)*, 2024, pp. 1702–1717.",
    "montgomery": "D. C. Montgomery and G. C. Runger, *Applied Statistics and Probability for Engineers*, 7th ed. Hoboken, NJ, USA: Wiley, 2018.",
    "mosteller": "F. Mosteller and D. L. Wallace, *Inference and Disputed Authorship: The Federalist*. Reading, MA, USA: Addison-Wesley, 1964.",
    "biber": "D. Biber, *Variation Across Speech and Writing*. Cambridge, U.K.: Cambridge Univ. Press, 1988.",
    "munoz": "A. Muñoz-Ortiz, C. Gómez-Rodríguez, and D. Vilares, “Contrasting linguistic patterns in human and LLM-generated news text,” *Artif. Intell. Rev.*, vol. 57, art. no. 265, 2024.",
    "herbold": "S. Herbold, A. Hautli-Janisz, U. Heuer, Z. Kikteva, and A. Trautsch, “A large-scale comparison of human-written versus ChatGPT-generated essays,” *Sci. Rep.*, vol. 13, art. no. 18617, 2023.",
    "reinhart": "A. Reinhart *et al.*, “Do LLMs write like humans? Variation in grammatical and rhetorical styles,” *Proc. Nat. Acad. Sci. USA*, vol. 122, no. 8, art. no. e2422455122, 2025.",
    "kobak": "D. Kobak, R. González-Márquez, E.-Á. Horvát, and J. Lause, “Delving into LLM-assisted writing in biomedical publications through excess vocabulary,” *Sci. Adv.*, vol. 11, no. 27, art. no. eadt3813, 2025.",
    "hc3": "B. Guo *et al.*, “How close is ChatGPT to human experts? Comparison corpus, evaluation, and detection,” arXiv:2301.07597, 2023.",
    "watermark": "J. Kirchenbauer, J. Geiping, Y. Wen, J. Katz, I. Miers, and T. Goldstein, “A watermark for large language models,” in *Proc. 40th Int. Conf. Mach. Learn.*, vol. 202, 2023, pp. 17061–17084.",
    "mgtbench": "X. He, X. Shen, Z. Chen, M. Backes, and Y. Zhang, “MGTBench: Benchmarking machine-generated text detection,” in *Proc. 2024 ACM SIGSAC Conf. Comput. Commun. Secur.*, 2024, pp. 2251–2265.",
    "m4": "Y. Wang *et al.*, “M4: Multi-generator, multi-domain, and multi-lingual black-box machine-generated text detection,” in *Proc. 18th Conf. Eur. Chapter Assoc. Comput. Linguistics (Vol. 1: Long Papers)*, 2024, pp. 1369–1407.",
    "raid": "L. Dugan *et al.*, “RAID: A shared benchmark for robust evaluation of machine-generated text detectors,” in *Proc. 62nd Annu. Meeting Assoc. Comput. Linguistics (Vol. 1: Long Papers)*, 2024, pp. 12463–12492.",
    "wu": "J. Wu, S. Yang, R. Zhan, Y. Yuan, L. S. Chao, and D. F. Wong, “A survey on LLM-generated text detection: Necessity, methods, and future directions,” *Comput. Linguistics*, vol. 51, no. 1, pp. 275–338, 2025.",
    "kaggle": "hasanyiitakbulut, “AI and human text dataset,” Kaggle. Accessed: Nov. 9, 2026. [Online]. Available: https://www.kaggle.com/datasets/hasanyiitakbulut/ai-and-human-text-dataset",
    "llmgen": "artnitolog, “llm-generated-texts,” Hugging Face dataset. Accessed: Nov. 15, 2026. [Online]. Available: https://huggingface.co/datasets/artnitolog/llm-generated-texts",
    "covington": "M. A. Covington and J. D. McFall, “Cutting the Gordian knot: The moving-average type–token ratio (MATTR),” *J. Quant. Linguistics*, vol. 17, no. 2, pp. 94–100, 2010.",
    "welch": "B. L. Welch, “The generalization of ‘Student’s’ problem when several different population variances are involved,” *Biometrika*, vol. 34, no. 1–2, pp. 28–35, 1947.",
    "cohen": "J. Cohen, *Statistical Power Analysis for the Behavioral Sciences*, 2nd ed. Hillsdale, NJ, USA: Lawrence Erlbaum, 1988.",
    "holm": "S. Holm, “A simple sequentially rejective multiple test procedure,” *Scand. J. Statist.*, vol. 6, no. 2, pp. 65–70, 1979.",
    "mannwhitney": "H. B. Mann and D. R. Whitney, “On a test of whether one of two random variables is stochastically larger than the other,” *Ann. Math. Statist.*, vol. 18, no. 1, pp. 50–60, 1947.",
    "domingos": "P. Domingos and M. Pazzani, “On the optimality of the simple Bayesian classifier under zero-one loss,” *Mach. Learn.*, vol. 29, pp. 103–130, 1997.",
    "friedman": "J. H. Friedman, “Greedy function approximation: A gradient boosting machine,” *Ann. Statist.*, vol. 29, no. 5, pp. 1189–1232, 2001.",
    "lightgbm": "G. Ke *et al.*, “LightGBM: A highly efficient gradient boosting decision tree,” in *Advances in Neural Information Processing Systems 30*, 2017, pp. 3146–3154.",
    "sklearn": "F. Pedregosa *et al.*, “Scikit-learn: Machine learning in Python,” *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.",
    "platt": "J. C. Platt, “Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,” in *Advances in Large Margin Classifiers*. Cambridge, MA, USA: MIT Press, 1999, pp. 61–74.",
    "niculescu": "A. Niculescu-Mizil and R. Caruana, “Predicting good probabilities with supervised learning,” in *Proc. 22nd Int. Conf. Mach. Learn.*, 2005, pp. 625–632.",
    "shapley": "L. S. Shapley, “A value for *n*-person games,” in *Contributions to the Theory of Games*, vol. II. Princeton, NJ, USA: Princeton Univ. Press, 1953, pp. 307–317.",
    "lundberg": "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in *Advances in Neural Information Processing Systems 30*, 2017, pp. 4765–4774.",
    "sundararajan": "M. Sundararajan and A. Najmi, “The many Shapley values for model explanation,” in *Proc. 37th Int. Conf. Mach. Learn.*, vol. 119, 2020, pp. 9269–9278.",
    "castro": "J. Castro, D. Gómez, and J. Tejada, “Polynomial calculation of the Shapley value based on sampling,” *Comput. Oper. Res.*, vol. 36, no. 5, pp. 1726–1730, 2009.",
    "fawcett": "T. Fawcett, “An introduction to ROC analysis,” *Pattern Recognit. Lett.*, vol. 27, no. 8, pp. 861–874, 2006.",
    "efron": "B. Efron, “Bootstrap methods: Another look at the jackknife,” *Ann. Statist.*, vol. 7, no. 1, pp. 1–26, 1979.",
    "naeini": "M. P. Naeini, G. F. Cooper, and M. Hauskrecht, “Obtaining well calibrated probabilities using Bayesian binning,” in *Proc. 29th AAAI Conf. Artif. Intell.*, 2015.",
    "akaike": "H. Akaike, “A new look at the statistical model identification,” *IEEE Trans. Autom. Control*, vol. 19, no. 6, pp. 716–723, 1974.",
    "schwarz": "G. Schwarz, “Estimating the dimension of a model,” *Ann. Statist.*, vol. 6, no. 2, pp. 461–464, 1978.",
    "brier": "G. W. Brier, “Verification of forecasts expressed in terms of probability,” *Mon. Weather Rev.*, vol. 78, no. 1, pp. 1–3, 1950.",
    "breiman": "L. Breiman, “Random forests,” *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.",
    "wilson": "E. B. Wilson, “Probable inference, the law of succession, and statistical inference,” *J. Amer. Statist. Assoc.*, vol. 22, no. 158, pp. 209–212, 1927.",
    "scipy": "P. Virtanen *et al.*, “SciPy 1.0: Fundamental algorithms for scientific computing in Python,” *Nature Methods*, vol. 17, no. 3, pp. 261–272, 2020.",
}


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def num(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace("-", "−")


def signed(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}".replace("-", "−")


def count(value: int) -> str:
    return f"{value:,}"


def load() -> tuple[dict, dict]:
    model = json.loads((ROOT / "backend" / "models" / "model.json").read_text(encoding="utf-8"))
    example = json.loads((FIGURES / "example.json").read_text(encoding="utf-8"))
    return model, example


def check_claims(model: dict) -> dict:
    """The prose makes qualitative claims about the results; stop if a retrained model no longer supports them."""
    effects, tests = model["effects_by_source"], model["hypothesis_tests"]
    reversing = [f for f, by_kind in effects.items()
                 if any(v > 0.1 for v in by_kind.values()) and any(v < -0.1 for v in by_kind.values())]
    assert len(reversing) == 11, reversing
    assert all(v < 0 for v in effects["word_evidence"].values())
    assert all(v > 0 for f in ("numbers", "punctuation_per_100_words", "lowercase_starts") for v in effects[f].values())
    surprisal = effects["word_surprisal"]
    assert all(surprisal[k] > 0 for k in surprisal if k.startswith("hc3-"))
    assert surprisal["llmgen-essay"] < 0 and surprisal["llmgen-wp"] < 0 < surprisal["llmgen-reuters"]
    assert abs(tests["word_evidence"]["cohens_d"]) >= 0.8
    assert max(abs(t["cohens_d"]) for f, t in tests.items() if f != "word_evidence") < 0.5
    assert all(t["significant_holm"] for t in tests.values())
    ranked = sorted(model["importance"]["rows"], key=lambda r: -r["auc_drop"])
    assert [r["feature"] for r in ranked[:4]] == ["word_evidence", "avg_word_length", "commas", "avg_sentence_length"]
    unseen = model["evaluation"]["unseen_source"]
    assert unseen["llmgen-wp"]["recall"] < 0.1 and unseen["llmgen-essay"]["specificity"] < 0.3
    return {"reversing": len(reversing)}


# ------------------------------------------------------------------------------------------------------ sections
def front_matter(paper: Paper, m: dict, facts: dict) -> None:
    ev = m["evaluation"]
    text, passages, cal = ev["text_level"], ev["length_matched"], m["calibration"]["test_after"]
    studied = sum(ev["by_source"][k]["balanced_accuracy"] for k in KINDS) / len(KINDS)
    unseen = sum(ev["unseen_source"][k]["balanced_accuracy"] for k in KINDS) / len(KINDS)
    paper.paragraph(TITLE, style="Paper Title")
    paper.author_grid(TEAM)
    paper.paragraph("Department of Computer Science, UIT University, Karachi, Pakistan", style="Affiliation")
    paper.paragraph("Course project, Probability and Statistics, Fall 2026 (instructor: Miss Samra Hassan)", style="Affiliation")
    paper.paragraph("", style="Affiliation")
    paper.two_columns()
    paper.labelled(
        "Abstract",
        "Software that flags machine-written text usually gives a verdict that the person being judged cannot check. "
        "This paper asks how far probability and statistics can go when every number behind a score has to be explainable. "
        "Each text is cut into passages of about 40 words, and each passage is described by 18 countable measurements. One of "
        "them weighs everyday words by Bayes’ rule, in the manner of Mosteller and Wallace. We trained gradient-boosted decision "
        f"trees on {count(m['source']['cleaning']['rows_out'])} texts from nine kinds of writing to combine the measurements. "
        "Platt scaling turns their output into a probability, and Shapley values split each passage’s score among the "
        "measurements so that the parts add up exactly. "
        f"On {count(m['split']['test_rows'])} held-out texts the score reaches {pct(text['confusion']['accuracy'])} accuracy "
        f"(AUC {text['auc']:.3f}; 95% interval {text['auc_ci_low']:.3f} to {text['auc_ci_high']:.3f}), with an expected "
        f"calibration error of {cal['ece']:.3f}. For single passages of 40 to 60 words, balanced accuracy falls to "
        f"{pct(passages['balanced_accuracy'])}. Eleven of the 18 measurements point in opposite directions in different kinds of "
        "writing, which helps explain why Naive Bayes, the model first proposed, manages only "
        f"{pct(m['model_comparison']['naive_bayes']['cv_accuracy'])} in cross-validation. When a whole kind of writing is held out "
        f"of training, mean balanced accuracy drops from {pct(studied)} to {pct(unseen)}, and to chance level for scientific "
        "abstracts. Transparent features can support a screening aid, but they cannot support an accusation.",
    )
    paper.labelled("Keywords", "AI-generated text detection, Bayes’ theorem, hypothesis testing, gradient boosting, probability "
                   "calibration, Shapley values, stylometry.")


def introduction(paper: Paper, m: dict) -> None:
    paper.section_heading("I", "Introduction and Background")
    paper.paragraph(
        "A student essay, a product review or a forum answer can now be written by a large language model in seconds. A teacher "
        "or editor who needs to know where such a text came from has little to go on. People are poor judges: in one experiment "
        "readers picked out generated text only 54% of the time, barely better than chance, until a statistical visualisation "
        "raised that to 72% [@gltr]. Software has not settled the matter either. A study of 14 detection tools found them "
        "neither accurate nor reliable [@weberwulff]. Several widely used detectors repeatedly labelled essays by non-native "
        "English writers as machine-made [@liang], and paraphrasing can erode the detection rates of whole families of methods "
        "[@sadasivan]."
    )
    paper.paragraph(
        "Many research detectors rely on the internal probabilities of large neural models [@detectgpt;@fastdetectgpt], or on "
        "classifiers trained over many such signals [@ghostbuster]. They can be accurate on the data they were built for. But "
        "someone accused on the strength of their output has no way to check the reasoning. This project takes the opposite "
        "route. Everything it measures can be counted by hand, and its probabilities come from methods taught in an "
        "introductory course [@montgomery] or from a few well-documented extensions of them."
    )
    paper.paragraph(
        "Statistically, the task is to estimate *P*(AI | *x*) from the measurements *x* of a text. Bayes’ theorem builds it from "
        "how likely *x* is in each group and how common each group is. We estimate these quantities from labelled data, test "
        "which measurements really differ, and check whether the probabilities can be trusted."
    )
    paper.paragraph("Three questions guide the work:", style="Body No Indent")
    paper.items([
        "Which countable properties of a short passage separate human from machine writing, and how large are the gaps?",
        "Do those gaps point the same way in every kind of writing?",
        "How accurately, and how honestly, can a score built from them judge unseen texts, including kinds of writing it never studied?",
    ])
    paper.paragraph(
        "The paper contributes a passage-based design that closes a length shortcut, which had pushed our first accuracy figure "
        "above 98%. It also shows that most measurements reverse direction between genres, gives a calibrated score whose "
        "explanation adds up exactly, and reports every kind of writing separately, including the case where it was never seen. "
        "The complete system runs as a web application that accepts pasted text, PDF and Word files."
    )


def related_work(paper: Paper) -> None:
    paper.section_heading("II", "Literature Review")
    paper.subsection("A", "Style as Statistical Evidence")
    paper.paragraph(
        "Counting words to settle authorship has a long record. Mosteller and Wallace attributed the disputed *Federalist* essays by "
        "applying Bayes’ theorem to the frequencies of ordinary function words [@mosteller]. Biber later showed that grammatical "
        "features travel in bundles and differ systematically between spoken and written registers [@biber]. That second finding "
        "matters here: a feature that signals informality in one register may signal something else in another."
    )
    paper.paragraph(
        "Recent work finds measurable differences between people and language models. Muñoz-Ortiz *et al.* compared journalists’ "
        "articles with those of six models. The models leaned on numerals and symbols, while people mixed short and long "
        "sentences more freely and used a wider stock of words [@munoz]. Herbold *et al.* gathered teachers’ ratings of essays by "
        "students and by ChatGPT, and the machine’s essays linked ideas with fewer discourse markers yet repeated words less "
        "[@herbold]. Reinhart *et al.* counted grammatical features of the kind Biber defined and saw that scaling a model up did "
        "not close its stylistic distance from human writers [@reinhart]. Across a whole literature, Kobak *et al.* traced the "
        "arrival of language models through a sudden surge of certain style words in biomedical abstracts [@kobak]."
    )
    paper.subsection("B", "Detecting Machine-Generated Text")
    paper.paragraph(
        "For HC3, human experts and ChatGPT answered the same questions, and the authors built three detectors from the pairs "
        "[@hc3]. GLTR colours each word by how probable a language model found it, which is the visual aid behind the human "
        "gain quoted above [@gltr]. DetectGPT and its faster successor ask whether a passage sits near a peak of a model’s "
        "probability surface [@detectgpt;@fastdetectgpt]. Ghostbuster searches combinations of probabilities from weaker "
        "models and then trains a classifier [@ghostbuster]. Watermarking works from the other end. It nudges a generator toward "
        "certain tokens so that a statistical test can find them later, but it helps only when the generator cooperates "
        "[@watermark]."
    )
    paper.subsection("C", "Limits and Fairness")
    paper.paragraph(
        "Benchmarks temper the optimism. MGTBench found that longer inputs help most detectors [@mgtbench]. In M4, a detector "
        "facing a new domain or generator tended to wave machine text through as human [@m4]. RAID’s stress tests agree: many "
        "detectors stumble when the generator is new to them, when its sampling settings change, or when the text is "
        "deliberately disturbed [@raid]. Sadasivan *et al.* go further. Recursive paraphrasing lowers detection sharply, and the "
        "best attainable performance is tied to how far apart the distributions of human and machine text lie [@sadasivan]. A "
        "recent survey names distribution shift, attacks and weak evaluation practice as open problems [@wu]. So we do not try "
        "to beat neural detectors. The aim is to measure, in the open, what simple features can and cannot do."
    )


def methodology_overview(paper: Paper) -> None:
    paper.section_heading("III", "Methodology")
    paper.paragraph("Fig. 1 shows how one text becomes a score. Table I lists the statistical methods used and why each "
                    "suits this study. Their results appear in Section IV.")
    paper.wide_figure(
        FIGURES / "fig1_pipeline.png",
        "How a text becomes a score. Shaded boxes show the word tables that feed the measurements, the explanation attached to "
        "each passage score, and the verdict bands.", 1,
    )


def data(paper: Paper, m: dict) -> None:
    cleaning, split = m["source"]["cleaning"], m["split"]
    lengths = m["length_confound"]
    abstract_lengths = lengths["text_word_count_by_source"]["kaggle-abstracts"]
    paper.subsection("A", "Data Sources")
    paper.paragraph(
        "Three public collections supply the human and machine texts (Table II). The Kaggle *AI and Human Text Dataset* (CC BY "
        "4.0) holds 6,069 academic-style samples, 3,000 written by people and 3,069 generated [@kaggle]. From HC3 (CC BY-SA 4.0) "
        "we took one human answer and one ChatGPT answer per question, at most 2,000 questions in each of five domains: "
        "finance, medicine, open questions, a computer-science wiki, and Reddit’s “explain like I’m five” forum [@hc3]. The "
        "third collection pairs student essays, Reuters news and stories from Reddit’s r/WritingPrompts with replies to the same "
        "prompts by seven models [@llmgen]. We used five of the models (GPT-4 Turbo, GPT-4o, Claude 3 Opus, Llama 3 70B and "
        "Command R+) and kept, for each prompt, the reply of one chosen at random. The other two were left out because many of "
        "their outputs were refusals, not in English, or duplicates. This collection’s page states no licence, so we use it for "
        "analysis only and redistribute none of its text."
    )
    paper.table("I", "Statistical Methods and Their Suitability", ["Method", "Why it suits this study"], [
        ["Stratified split, cross-validation", "same mix of kinds; unseen test texts"],
        ["Descriptive statistics, fitted curves", "shape of each measurement; normality"],
        ["Welch’s *t*-test, Holm", "unequal variances; 18 tests need control"],
        ["Cohen’s *d*", "*n* ≈ 20,000 makes tiny gaps significant"],
        ["Mann–Whitney test", "check without assuming normality"],
        ["Bayes on words, add-one smoothing", "counts become likelihoods, never zero"],
        ["Naive Bayes, Gaussian, trees", "from simplest model upward"],
        ["AIC, BIC", "fit penalised for parameters"],
        ["Platt scaling, calibration error", "a score must mean a probability"],
        ["ROC/AUC, bootstrap, Wilson", "threshold-free ranking, uncertainty"],
        ["Shapley, permutation importance", "exact split; what the model uses"],
    ], [1.6, 1.82], align_left=(0, 1))
    rows = []
    sources = {"kaggle-abstracts": ("Kaggle", "not recorded"), "llmgen-essay": ("llm-gen", "five models"),
               "llmgen-reuters": ("llm-gen", "five models"), "llmgen-wp": ("llm-gen", "five models")}
    for kind in KINDS:
        source, writer = sources.get(kind, ("HC3", "ChatGPT"))
        total_rows = cleaning["rows_by_source"][kind]
        parts = split["by_source"][kind]
        rows.append([KIND_NAMES[kind], source, writer, count(total_rows), count(parts["train"]), count(parts["test"])])
    rows.append(["All", "", "", count(cleaning["rows_out"]), count(split["train_rows"]), count(split["test_rows"])])
    paper.table("II", "Corpus After Cleaning", ["Kind", "Source", "AI writer", "Texts", "Study", "Test"], rows,
                [0.82, 0.52, 0.72, 0.5, 0.44, 0.42], align_left=(0, 1, 2),
                note="“llm-gen” is the llm-generated-texts collection [@llmgen].")
    paper.subsection("B", "Cleaning and Splitting")
    paper.paragraph(
        "Formatting can give away a source without saying anything about style. HC3’s human answers had been pre-tokenised "
        "(“do n’t”, “word .”), so we restored ordinary spacing. Model essays often arrived with Markdown titles and bold words, "
        "which we removed, and paragraph breaks were made uniform across both groups. We then discarded "
        f"{cleaning['duplicates_removed']} exact duplicates and {cleaning['too_short_removed']} texts shorter than 20 words, "
        f"which left {count(cleaning['rows_out'])} texts ({count(cleaning['class_counts']['human'])} human, "
        f"{count(cleaning['class_counts']['ai'])} AI). Before any statistic was computed, these were split 80:20 into study and "
        "test sets, stratified by kind of writing and author type."
    )
    paper.subsection("C", "A Length Shortcut")
    paper.paragraph(
        "Our first model scored whole abstracts and reported an accuracy above 98%, but the figure was misleading. Human "
        f"abstracts averaged {abstract_lengths['human']['mean']:.0f} words against {abstract_lengths['ai']['mean']:.0f} for "
        "generated ones. The plain ratio of distinct words to total words also falls as a text gets longer (*r* = −0.89 with "
        "word count in that data), so the model was largely measuring length. Two changes remove most of the confound. Every "
        "text is scored as passages of similar size, and vocabulary variety is taken as a moving average over 20-word windows "
        "[@covington]; in the final data it barely correlates with passage length "
        f"(*r* = {num(lengths['correlation_with_word_count']['vocabulary_variety'])}). "
        "The episode is easy to repeat, because a length-dependent feature quietly learns the difference in length between groups."
    )


def method(paper: Paper, m: dict) -> None:
    split, we = m["split"], m["word_evidence"]
    paper.subsection("D", "Passages and Sampling")
    paper.paragraph(
        "A text is split into sentences, and consecutive sentences are gathered until a passage holds at least "
        f"{m['settings']['passage_words']} words. A short remainder joins the previous passage. For description and testing we "
        f"draw one passage at random from every study text. The {count(split['train_rows'])} resulting observations "
        f"({count(split['train_counts']['human'])} human, {count(split['train_counts']['ai'])} AI) are independent. Counting "
        "every passage would instead let long texts vote many times and overstate the certainty of each test. The final "
        f"classifier is fitted on all {count(split['train_passages'])} study passages, weighted so that each text counts once and "
        "each of the 18 combinations of kind and author type carries the same total weight."
    )
    paper.subsection("E", "Eighteen Measurements")
    paper.paragraph(
        "Table III lists the measurements in five families. Most are simple rates per 100 words. Em and en dashes are "
        "deliberately left out of every count. Punctuation habits like this can change from one model generation to the next, "
        "and a rule learned from 2022 answers could easily mislead today."
    )
    paper.subsection("F", "Evidence from Everyday Words")
    paper.paragraph(
        "The strongest measurement adapts the Mosteller–Wallace method. Its vocabulary *V* holds the "
        f"{len(we['vocabulary'])} words found in at least {pct(we['min_share'], 0)} of the study texts of every one of the nine "
        "kinds. That rule strips out topic words such as “patients” or “stocks”. All other words share one pooled slot, which "
        f"gives *K* = |*V*| + 1 = {len(we['vocabulary']) + 1} slots. With *n*~c~(*w*) the count of word *w* in class *c* (human H "
        "or AI) and *N*~c~ the number of words in that class, add-one smoothing gives"
    )
    paper.equation([mr("P"), paren([mr("w"), mr("∣"), mr("c")]), mr("="),
                    frac([sub(mr("n"), mr("c")), paren([mr("w")]), mr("+1")], [sub(mr("N"), mr("c")), mr("+"), mr("K")])])
    paper.paragraph("and each slot receives a log likelihood ratio", style="Body No Indent")
    paper.equation([mr("λ"), paren([mr("w")]), mr("="), func("ln", [mr("P"), paren([mr("w"), mr("∣"), mr("AI", plain=True)])]),
                    mr("−"), func("ln", [mr("P"), paren([mr("w"), mr("∣"), mr("H", plain=True)])])])
    paper.paragraph("which is positive when *w* is more typical of the AI texts. A passage of *m* words is scored by the mean,",
                    style="Body No Indent")
    paper.equation([mr("E"), mr("="), frac([mr("1")], [mr("m")]),
                    total([mr("i=1")], [mr("m")], [mr("λ"), paren([sub(mr("w"), mr("i"))])])])
    paper.paragraph(
        "so that its value does not grow with passage length. A study passage measured with counts that included its own words "
        "would already “know” its label. We therefore cross-fit: the study texts are divided into five folds, and each fold is "
        "measured with a table counted on the other four. Test texts use a table counted on all study texts. Word surprise, the "
        "second table-based measurement, is the mean number of bits −log~2~ *P*(*w*) under a unigram model of the study texts. "
        "That model keeps the 20,000 commonest words and treats the rest as unseen."
    )

    groups = [
        ("Sentence shape", [("Sentence length", "mean words per sentence"),
                            ("Sentence rhythm", "standard deviation of sentence lengths")]),
        ("Word choice", [("Everyday-word evidence", "mean log likelihood ratio, (3)"),
                         ("Word surprise", "mean −log~2~ *P*(*w*), in bits"),
                         ("Word length", "letters per word"),
                         ("Vocabulary variety", "MATTR over 20-word windows [@covington]"),
                         ("Formal connectives", "“however”, “in conclusion”, … per 100")]),
        ("Specifics", [("Figures", "numbers in digits per 100 words"),
                       ("Words in capitals", "acronyms such as IRS or DNA per 100 words")]),
        ("Voice", [("Contractions", "“don’t”, “it’s” per 100 words"),
                   ("First person", "I, me, we, our … per 100 words"),
                   ("Addressing the reader", "you, your per 100 words"),
                   ("Questions, exclamations", "? and ! per 100 words"),
                   ("Lower-case starts", "share of sentences opening in lower case"),
                   ("And/But/So openings", "share of sentences opening And/But/So/Or")]),
        ("Punctuation", [("Punctuation", ", . ; : ! ? ( ) quotes, hyphens per 100 words"),
                         ("Commas", "commas per 100 words"),
                         ("Semicolons, typed dashes", "“;” and “ - ” per 100 words")]),
    ]
    rows, headings = [], []
    for family, entries in groups:
        headings.append(len(rows))
        rows.append([family, ""])
        rows.extend([[name, definition] for name, definition in entries])
    paper.table("III", "The Eighteen Measurements", ["Measurement", "Definition (per passage)"], rows, [1.3, 2.12],
                align_left=(0, 1), group_rows=headings)

    paper.subsection("G", "Group Comparisons")
    paper.paragraph("Human and AI passages are compared on every measurement with Welch’s *t* statistic [@welch], which does not "
                    "assume equal variances:")
    paper.equation([mr("t"), mr("="), frac([sub(bar([mr("x")]), mr("H", plain=True)), mr("−"), sub(bar([mr("x")]), mr("AI", plain=True))],
                    [sqrt([frac([subsup(mr("s"), mr("H", plain=True), mr("2"))], [sub(mr("n"), mr("H", plain=True))]), mr("+"),
                           frac([subsup(mr("s"), mr("AI", plain=True), mr("2"))], [sub(mr("n"), mr("AI", plain=True))])])])])
    paper.paragraph(
        "Because some 20,000 observations make even trivial gaps “significant”, we also report Cohen’s *d*, the difference in "
        "means divided by the pooled standard deviation [@cohen]. The 18 *p*-values are adjusted by Holm’s step-down method "
        "[@holm]. Without that, if the 18 tests were independent and no gap existed, running them at the 5% level would still "
        "raise at least one false alarm about 60% of the time. A Mann–Whitney test [@mannwhitney] checks that the conclusions "
        "do not rest on normality, and normal, log-normal, gamma and beta curves are fitted and compared by AIC [@akaike].",
        style="Body No Indent",
    )

    paper.subsection("H", "Three Classifiers")
    paper.paragraph(
        "*Naive Bayes*, the proposal’s model, assumes that the measurements are independent given the author type, and gives "
        "each a normal density *f*. The posterior log-odds of AI are then"
    )
    paper.equation([mr("Λ"), paren([mr("x")]), mr("="),
                    func("ln", [frac([mr("P"), paren([mr("AI", plain=True)])], [mr("P"), paren([mr("H", plain=True)])])]), mr("+"),
                    total([mr("j=1")], [mr("18")], [func("ln", [frac(
                        [sub(mr("f"), mr("AI", plain=True)), paren([sub(mr("x"), mr("j"))])],
                        [sub(mr("f"), mr("H", plain=True)), paren([sub(mr("x"), mr("j"))])])])])])
    corr = m["independence_check"]
    names = corr["feature_names"]
    i, j = names.index("avg_word_length"), names.index("word_surprisal")
    paper.paragraph(
        "where *P*(AI) and *P*(H) are the class priors. The independence assumption is plainly false here: word length and word "
        f"surprise correlate at *r* = {corr['human'][i][j]:.2f} in human passages and {corr['ai'][i][j]:.2f} in AI ones. "
        "Naive Bayes can still classify well when the assumption fails [@domingos].",
        style="Body No Indent",
    )
    boost = m["boosted"]
    paper.paragraph(
        "A *full-covariance Gaussian* (quadratic discriminant analysis) keeps the correlations, but it still describes a mixture "
        "of nine kinds of writing with one bell-shaped cloud per class. The deployed model is a *gradient-boosted ensemble* of "
        "decision trees [@friedman], in the histogram-based form popularised by LightGBM [@lightgbm] and implemented in "
        f"scikit-learn [@sklearn]. It uses {boost['max_iter']} trees of depth {boost['max_depth']} with learning rate "
        f"{boost['learning_rate']}. Each tree corrects the errors left by the ones before it, and a path through a tree lets "
        "the meaning of one measurement depend on another."
    )

    cal = m["calibration"]
    paper.subsection("I", "From Passages to a Verdict")
    paper.paragraph(
        "For a text with *n* passages the trees give log-odds *z*~k~. These are averaged rather than added, since a sum would "
        "let a long document grow arbitrarily certain by repeating correlated evidence. The mean is passed through Platt’s "
        "two-parameter logistic map [@platt],"
    )
    paper.equation([hat([mr("p")]), mr("="), mr("σ"), paren([mr("a"), bar([mr("z")]), mr("+"), mr("b")]), mr(",  "),
                    mr("σ"), paren([mr("u")]), mr("="), frac([mr("1")], [mr("1+"), sup(mr("e"), mr("−u"))])])
    paper.paragraph(
        "with *a* and *b* fitted by maximum likelihood to cross-validated whole-text scores of the study set. Calibration is "
        "therefore learned from predictions made for texts the model had not seen, and boosted trees often need this correction "
        "[@niculescu]. When *n* ≥ 3, a 95% *t* interval for the mean log-odds is mapped through (6). It reflects disagreement "
        "between passages only, not uncertainty about the model or the data. Probabilities below 35% are reported as likely "
        "human and above 65% as likely AI; the rest are “cannot tell”. A text in which fewer than 60% of the words are known to "
        "the model, such as one in another language, is always reported as “cannot tell”.",
        style="Body No Indent",
    )

    paper.subsection("J", "Explaining a Score")
    paper.paragraph(
        "Shapley’s value from cooperative game theory divides a payoff among players according to their average marginal "
        "contribution [@shapley], and it has become a standard way to explain model outputs [@lundberg]. Here the players are "
        "the measurements and the payoff is a passage’s log-odds. Let *v*(*S*) be the model’s output when the measurements in "
        "*S* take the passage’s values and all others take those of a baseline passage, the per-measurement median of the study "
        "passages. For *M* orderings π of the measurements, with *S*~j~ the set switched on before measurement *j*,"
    )
    paper.equation([sub(mr("φ"), mr("j")), mr("="), frac([mr("1")], [mr("M")]),
                    total([mr("π")], None, [paren([mr("v"), paren([sub(mr("S"), mr("j")), mr("∪"), paren([mr("j")], "{", "}")]),
                                                  mr("−"), mr("v"), paren([sub(mr("S"), mr("j"))])], "[", "]")])])
    paper.paragraph(
        "This is the “baseline” form of the Shapley value [@sundararajan]. We estimate it by sampling orderings together with "
        "their reverses [@castro], at most 64 per passage. Every ordering walks a path from the baseline to the passage, so its "
        "steps telescope, and for each passage",
        style="Body No Indent",
    )
    paper.equation([sub(mr("z"), mr("k")), mr("="), sub(mr("z"), mr("0")), mr("+"),
                    total([mr("j=1")], [mr("18")], [sub(mr("φ"), mr("kj"))])])
    paper.paragraph("holds exactly however many orderings are drawn. A text’s explanation is the average over its passages.",
                    style="Body No Indent")

    paper.subsection("K", "Evaluation Protocol")
    paper.paragraph(
        "Test texts are scored exactly as the application scores pasted text, with a 0.5 threshold. We report accuracy with a "
        "95% Wilson interval [@wilson], the share of AI texts caught (recall), the share of human texts cleared (specificity) "
        "and their mean (balanced accuracy). We also report the area under the ROC curve (AUC) [@fawcett] with a 95% bootstrap "
        "interval from 1,000 resamples [@efron], and calibration through expected calibration error over ten bins [@naeini], "
        "log loss and Brier score [@brier]. Further runs score only 40–60-word test passages, report each kind of writing, and "
        "remove each kind in turn from training, word tables included, before testing on it (leave-one-kind-out, without "
        "recalibration). Models are compared by five-fold cross-validation on study texts, and the two Gaussian models also by "
        "AIC and BIC [@schwarz]. Permutation importance [@breiman] shows what the trees rely on: it is the fall in AUC when one "
        "measurement is shuffled among test passages."
    )

    paper.subsection("L", "Implementation")
    paper.paragraph(
        "The method runs as a Flask service behind a one-page React interface. The statistics are pure Python functions, checked "
        "against hand calculations or SciPy [@scipy]. They are covered, with the rest of the system, by 358 back-end and 114 "
        "front-end automated tests. The application and these figures read the same training output, and text is processed in "
        "memory and never stored."
    )
    if REPOSITORY_URL:
        paper.link("Code and instructions:", REPOSITORY_URL)


def results(paper: Paper, m: dict, example: dict, facts: dict) -> None:
    tests, effects, we = m["hypothesis_tests"], m["effects_by_source"], m["word_evidence"]
    ev = m["evaluation"]
    text, passages = ev["text_level"], ev["length_matched"]
    importance = {r["feature"]: r["auc_drop"] for r in m["importance"]["rows"]}
    paper.section_heading("IV", "Results and Discussion")
    paper.subsection("A", "Which Measurements Separate the Groups")
    largest_p = max(t["p_holm"] for t in tests.values())
    mantissa, exponent = f"{largest_p:.1e}".split("e")
    vocabulary = we["vocabulary"]
    index = vocabulary.index("important")
    paper.paragraph(
        f"All 18 differences in means survive Holm’s adjustment (largest adjusted *p* = {mantissa} × 10^−{abs(int(exponent))}^), yet "
        f"most are small (Table IV). Only everyday-word evidence reaches a large effect (|*d*| = {abs(tests['word_evidence']['cohens_d']):.2f}). "
        f"Figures ({abs(tests['numbers']['cohens_d']):.2f}), punctuation ({abs(tests['punctuation_per_100_words']['cohens_d']):.2f}) "
        f"and semicolons or typed dashes ({abs(tests['semicolons_dashes']['cohens_d']):.2f}) come next, and the rest fall below 0.3. "
        "Even the best measurement leaves the two distributions heavily overlapped (Fig. 2), so no single count can decide a case. "
        f"Among words, “important” leans furthest toward AI, with {count(we['ai_counts'][index])} uses in AI study texts against "
        f"{count(we['human_counts'][index])} in human ones, followed by “lead”, “help”, “may”, “often” and “can”. The human side is "
        "led by “three”, “then”, “no”, “after”, “I” and “most”. This recalls the excess style words that Kobak *et al.* "
        "observed after language models arrived [@kobak]: hedged, advisory vocabulary on one side, counting and narrating words "
        "on the other."
    )

    paper.subsection("B", "Direction Depends on the Kind of Writing")
    paper.paragraph(
        "Fig. 3 holds the central finding. Eleven of the 18 measurements lean clearly (|*d*| > 0.1) toward people in "
        "at least one kind of writing and toward machines in another. Long sentences point to a person in abstracts (*d* = "
        f"{signed(effects['avg_sentence_length']['kaggle-abstracts'])}) but to ChatGPT in finance answers "
        f"({signed(effects['avg_sentence_length']['hc3-finance'])}). The first person is a machine habit in abstracts "
        f"({signed(effects['first_person']['kaggle-abstracts'])}) and a human one in medical answers "
        f"({signed(effects['first_person']['hc3-medicine'])}). Word surprise splits the sources. In every HC3 domain people chose "
        "less predictable words than ChatGPT "
        f"(*d* from {signed(min(v for k, v in effects['word_surprisal'].items() if k.startswith('hc3-')))} to "
        f"{signed(max(v for k, v in effects['word_surprisal'].items() if k.startswith('hc3-')))}), while in essays and stories "
        "written by newer models it was the machine that used rarer words "
        f"(*d* ≈ {signed(effects['word_surprisal']['llmgen-essay'], 1)} in both). News "
        f"from the same models did not follow ({signed(effects['word_surprisal']['llmgen-reuters'])}). Genre and model generation "
        "change together in these data, so we cannot tell which of the two drives such reversals."
    )
    # Floats sit here so Word can fill each column before reserving space for them.
    paper.wide_figure(
        FIGURES / "fig3_effects.png",
        "Cohen’s *d* of every measurement within each kind of writing (study passages). A row that changes colour means that the "
        "same property points toward people in one genre and toward machines in another.", 3, place="bottom",
    )
    paper.figure(
        FIGURES / "fig2_word_evidence.png",
        "Everyday-word evidence in one random passage per study text, with fitted normal densities. The normal family had the "
        "lowest AIC for both groups.", 2,
    )
    order = [("avg_sentence_length", "Sentence length", 1), ("sentence_length_sd", "Sentence rhythm", 1),
             ("word_evidence", "Word evidence", 3), ("word_surprisal", "Word surprise", 2), ("avg_word_length", "Word length", 2),
             ("vocabulary_variety", "Vocabulary variety", 3), ("formal_connectives", "Formal connectives", 2),
             ("numbers", "Figures", 2), ("capital_words", "Words in capitals", 2), ("contractions", "Contractions", 2),
             ("first_person", "First person", 2), ("second_person", "Addressing reader", 2),
             ("questions_exclamations", "Questions, exclam.", 2), ("lowercase_starts", "Lower-case starts", 3),
             ("conjunction_starts", "And/But/So openings", 3), ("punctuation_per_100_words", "Punctuation", 2),
             ("commas", "Commas", 2), ("semicolons_dashes", "Semicolons, dashes", 2)]
    rows = [[label, num(tests[f]["mean_1"], d), num(tests[f]["mean_2"], d), signed(tests[f]["cohens_d"]),
             num(importance[f], 3)] for f, label, d in order]
    paper.table("IV", "Group Means, Effect Sizes and Permutation Importance",
                ["Measurement", "Human", "AI", "*d*", "ΔAUC"], rows, [1.32, 0.55, 0.55, 0.5, 0.5],
                note="Means and Cohen’s *d* (human minus AI) from one passage per study text; units as in Table III. ΔAUC is the fall "
                     "in AUC when the measurement is shuffled among 40–60-word test passages.")
    paper.paragraph(
        "A few signals keep their direction everywhere. AI passages score higher on everyday-word evidence in all nine kinds, and "
        "human passages use more figures, more punctuation and more lower-case sentence openings in all nine. The reversals "
        "matter for modelling: Naive Bayes with one normal curve per class cannot express “long sentences suggest a person in an "
        "abstract and a machine in a finance answer”, and neither can a weighted sum. They also qualify earlier work. Our news "
        "texts agree with Muñoz-Ortiz *et al.* [@munoz] that people vary sentence length more, but not that models use more "
        "numbers, since people used more figures in every kind here. A feature’s direction belongs to a corpus, not to machine "
        "writing in general. Our essays do agree with Herbold *et al.* [@herbold] that generated essays vary their vocabulary "
        f"more (*d* = {signed(effects['vocabulary_variety']['llmgen-essay'])})."
    )

    mc = m["model_comparison"]
    nb, qda, trees = mc["naive_bayes"], mc["qda"], mc["boosted"]
    paper.subsection("C", "Choosing the Classifier")
    paper.paragraph(
        f"In cross-validation Naive Bayes classifies {pct(nb['cv_accuracy'])} of study texts correctly and the full Gaussian "
        f"{pct(qda['cv_accuracy'])}, while the boosted trees reach {pct(trees['cv_accuracy'])} (Table V). AIC and BIC prefer the "
        f"full Gaussian to Naive Bayes by a wide margin (ΔBIC ≈ {count(int(round(nb['bic'] - qda['bic'], -2)))}), which confirms "
        "that the correlations carry information, yet both remain far behind the trees. Both Gaussian models are also badly "
        f"overconfident: their log losses ({nb['cv_log_loss']:.2f} and {qda['cv_log_loss']:.2f}) are nearly four times that of "
        f"the trees ({trees['cv_log_loss']:.2f}). Tree depth mattered too. Depth 5 beat depth 3 on the test texts (87.4% against "
        "84.6% in that comparison), and doubling the number of trees at half the learning rate added nothing."
    )
    cm, pm = text["confusion"], passages["confusion"]
    intervals = {}
    for key, c in (("text", cm), ("passages", pm)):
        correct = c["true_positive"] + c["true_negative"]
        low, high = wilson_interval(correct, correct + c["false_positive"] + c["false_negative"])
        intervals[key] = f"{low * 100:.1f}–{high * 100:.1f}"
    paper.subsection("D", "Held-Out Performance")
    paper.paragraph(
        f"On the {count(text['n'])} test texts the calibrated score reaches {pct(cm['accuracy'])} accuracy (95% interval "
        f"{intervals['text']}%) and an AUC of "
        f"{text['auc']:.3f} (Table VI, Fig. 4). The errors are fairly even: {cm['false_positive']} human texts were flagged and "
        f"{cm['false_negative']} machine texts missed. A single passage is much harder to judge. Restricted to 40–60-word "
        f"passages, balanced accuracy falls to {pct(passages['balanced_accuracy'])} and AUC to {passages['auc']:.3f}. This agrees "
        "with benchmark evidence that longer inputs are easier [@mgtbench], and it is why the application warns that scores for "
        "short texts should be read loosely."
    )
    paper.table(
        "V", "Five-Fold Cross-Validation on Study Texts",
        ["Model", "Param.", "Accuracy", "AUC", "Log loss", "Brier"],
        [["Naive Bayes", str(nb["n_parameters"]), pct(nb["cv_accuracy"]), f"{nb['cv_auc']:.3f}", f"{nb['cv_log_loss']:.3f}", f"{nb['cv_brier']:.3f}"],
         ["Full Gaussian", str(qda["n_parameters"]), pct(qda["cv_accuracy"]), f"{qda['cv_auc']:.3f}", f"{qda['cv_log_loss']:.3f}", f"{qda['cv_brier']:.3f}"],
         ["Boosted trees", f"{trees['n_trees']} trees", pct(trees["cv_accuracy"]), f"{trees['cv_auc']:.3f}", f"{trees['cv_log_loss']:.3f}", f"{trees['cv_brier']:.3f}"]],
        [0.95, 0.58, 0.55, 0.42, 0.5, 0.42],
        note="Whole texts scored by averaging passage log-odds. The Gaussian models were fitted on one passage per text, the trees "
             "on all passages; each score is for texts unseen during fitting.",
    )

    measures = [
        ("Items (human / AI)", f"{count(text['n_human'])} / {count(text['n_ai'])}", f"{count(passages['n_human'])} / {count(passages['n_ai'])}"),
        ("True positives (AI caught)", count(cm["true_positive"]), count(pm["true_positive"])),
        ("False negatives (AI missed)", count(cm["false_negative"]), count(pm["false_negative"])),
        ("True negatives (human cleared)", count(cm["true_negative"]), count(pm["true_negative"])),
        ("False positives (human flagged)", count(cm["false_positive"]), count(pm["false_positive"])),
        ("Accuracy (95% interval)", f"{pct(cm['accuracy'])} ({intervals['text']})", f"{pct(pm['accuracy'])} ({intervals['passages']})"),
        ("Recall", pct(text["recall"]), pct(passages["recall"])),
        ("Specificity", pct(text["specificity"]), pct(passages["specificity"])),
        ("Balanced accuracy", pct(text["balanced_accuracy"]), pct(passages["balanced_accuracy"])),
        ("AUC (95% interval)", f"{text['auc']:.3f} ({text['auc_ci_low']:.3f}–{text['auc_ci_high']:.3f})",
         f"{passages['auc']:.3f} ({passages['auc_ci_low']:.3f}–{passages['auc_ci_high']:.3f})"),
    ]
    paper.table("VI", "Results on Held-Out Texts", ["Measure", "Whole texts", "40–60-word passages"],
                [list(r) for r in measures], [1.48, 0.98, 0.98],
                note="Passage intervals ignore clustering by text, so they are a little narrow.")

    before, after = m["calibration"]["test_before"], m["calibration"]["test_after"]
    paper.subsection("E", "Calibration")
    paper.figure_pair(
        (FIGURES / "fig4_roc.png", "ROC curves on held-out data. The circle marks the 0.5 decision threshold used for whole "
         "texts.", 4),
        (FIGURES / "fig5_reliability.png", "Reliability of the calibrated score on test texts (top) and the number of texts in each "
         "probability bin (bottom).", 5),
    )
    paper.paragraph(
        f"Fig. 5 sets predicted probabilities against what happened. The fitted slope *a* = {m['calibration']['slope']:.2f} is "
        "above one, which means the averaged raw score is too cautious and calibration has to stretch it "
        f"(*b* = {num(m['calibration']['intercept'])}). On the test set, expected calibration error falls from {before['ece']:.3f} to "
        f"{after['ece']:.3f}, log loss from {before['log_loss']:.3f} to {after['log_loss']:.3f} and Brier score from "
        f"{before['brier']:.3f} to {after['brier']:.3f}. A reported 80% is therefore right about 80% of the time, though only for "
        "texts that resemble the study data."
    )

    by, never = ev["by_source"], ev["unseen_source"]
    studied_mean = sum(by[k]["balanced_accuracy"] for k in KINDS) / len(KINDS)
    never_mean = sum(never[k]["balanced_accuracy"] for k in KINDS) / len(KINDS)
    paper.subsection("F", "Kinds of Writing, Studied and Unstudied")
    paper.paragraph(
        f"Averages hide weak spots (Table VII). Balanced accuracy ranges from {pct(by['hc3-medicine']['balanced_accuracy'])} on "
        f"medical answers to {pct(by['llmgen-essay']['balanced_accuracy'])} on student essays, where fewer than half of the human "
        f"essays ({pct(by['llmgen-essay']['specificity'])}) were cleared. Human entries in the computer-science wiki fared little "
        f"better ({pct(by['hc3-wiki_csai']['specificity'])}). The leave-one-kind-out results are more sobering (Fig. 6): mean "
        f"balanced accuracy falls from {pct(studied_mean)} to {pct(never_mean)}. For abstracts it drops to "
        f"{pct(never['kaggle-abstracts']['balanced_accuracy'])} (AUC {never['kaggle-abstracts']['auc']:.2f}, slightly worse than "
        "guessing), and essays and stories fall to about 51%. The direction of failure is not constant either. Unseen stories "
        f"were almost all judged human, with only {pct(never['llmgen-wp']['recall'])} of machine stories caught, as M4 found for "
        "new material [@m4]. Unseen essays failed the other way, with "
        f"{pct(1 - never['llmgen-essay']['specificity'], 0)} of human essays flagged. Finance and medical answers were still "
        f"classified well without being studied ({pct(never['hc3-finance']['balanced_accuracy'])} and "
        f"{pct(never['hc3-medicine']['balanced_accuracy'])}), plausibly because the other HC3 domains pair people with the same "
        "model."
    )
    rows = []
    for k in KINDS:
        a, b = by[k], never[k]
        rows.append([KIND_NAMES[k], pct(a["balanced_accuracy"]), pct(a["recall"]), pct(a["specificity"]),
                     pct(b["balanced_accuracy"]), pct(b["recall"]), pct(b["specificity"])])
    paper.table("VII", "Held-Out Results by Kind of Writing, Studied and Never Studied",
                ["Kind", "Bal.", "AI", "Hum.", "Bal.", "AI", "Hum."], rows, [0.8, 0.44, 0.44, 0.44, 0.44, 0.44, 0.44],
                note="Columns 2–4: model trained with the kind; columns 5–7: model that never saw it. Bal. = balanced accuracy; "
                     "AI = AI texts caught; Hum. = human texts cleared.")

    commas = tests["commas"]
    paper.subsection("G", "What the Model Relies On")
    paper.paragraph(
        f"Everyday-word evidence leads by a wide margin: AUC falls by {importance['word_evidence']:.3f} when it is shuffled (Table "
        f"IV), ahead of word length ({importance['avg_word_length']:.3f}), commas ({importance['commas']:.3f}) and sentence length "
        f"({importance['avg_sentence_length']:.3f}). Commas are instructive. Their overall effect is negligible (*d* = "
        f"{num(commas['cohens_d'])}) and the rank test cannot separate the groups (*p* = {commas['mann_whitney_p']:.2f}), yet the "
        "trees depend heavily on them, most likely because comma use marks people in some genres and machines in others. Testing "
        "one variable at a time can badly understate how useful a measurement becomes once a model may combine it with others."
    )

    paper.subsection("H", "One Verdict, Explained")
    top = dict(example["top"])
    pull_back = -(top["avg_sentence_length"] + top["sentence_length_sd"])
    paper.paragraph(
        f"Fig. 7 traces a held-out ChatGPT answer of {example['words']} words about unsold cars, one of the application’s built-in "
        f"examples [@hc3]. A typical passage starts at log-odds {signed(example['baseline'])}. The answer’s everyday wording adds "
        f"{top['word_evidence']:.2f}, commas {top['commas']:.2f} and word length {top['avg_word_length']:.2f}, while sentence length "
        f"and rhythm pull {pull_back:.2f} back toward human. The mean over its two passages is {signed(example['raw'])}, calibrated "
        f"to {signed(example['calibrated'])}, a {pct(example['probability'])} chance of AI. The application’s human example scores "
        f"{pct(example['human_example_probability'])}. These two cases illustrate the explanation; they are not evidence of accuracy."
    )


def discussion(paper: Paper, m: dict) -> None:
    tests = m["hypothesis_tests"]
    text = m["evaluation"]["text_level"]
    corr = m["length_confound"]["correlation_with_word_count"]
    paper.subsection("I", "What the Proposal Expected")
    paper.paragraph(
        "The proposal predicted steadier sentence lengths and less stylistic variety in AI text. The data do not bear this out. "
        f"Sentence-length variation was slightly higher in AI passages (*d* = {num(tests['sentence_length_sd']['cohens_d'])}) and "
        f"changed sign between genres, and vocabulary variety barely differed (*d* = "
        f"{signed(tests['vocabulary_variety']['cohens_d'])}), although rhythm measured on two or three sentences is noisy. The "
        "reliable signals were humbler: which common words appear, how often figures are cited and how much punctuation a "
        "writer uses."
    )
    # Anchored here so the pair lands at the top of the page after the Results text that introduces it.
    paper.figure_pair(
        (FIGURES / "fig6_unseen.png", "Balanced accuracy on each kind of writing when it was part of training and when it was not. "
         "Labels give the two percentages in that order.", 6),
        (FIGURES / "fig7_waterfall.png", "Shapley decomposition of one held-out ChatGPT answer. Hatched bars push toward AI, plain "
         "blue bars toward human; the bars add exactly to the raw score.", 7),
    )
    paper.subsection("J", "Who Gets Flagged")
    paper.paragraph(
        "The costliest error is to accuse a person. At the 0.5 threshold about one human test text in eight "
        f"({pct(1 - text['specificity'])}) was flagged, and the rate was far higher for essays and encyclopedia-style entries, "
        "plausibly because their general, advisory vocabulary resembles machine output. Liang *et al.* documented a related "
        "harm to non-native English writers [@liang]. We have no data on such writers and no reason to expect our system to "
        "treat them more fairly. The application therefore warns against using its score alone and keeps a “cannot tell” band."
    )
    paper.subsection("K", "What an Explanation Can Say")
    paper.paragraph(
        "A Shapley share says how far one measurement moved this score away from that of a typical passage. It does not say why "
        "a writer wrote that way, it depends on the baseline, and correlated measurements divide credit in surprising ways. Its "
        "merit is that it is exact and open to challenge: a reader can look at the highlighted sentences and disagree."
    )
    paper.subsection("L", "Limitations")
    paper.paragraph(
        "*Narrow population.* All texts are English and come from nine genres, and many of the machine texts come from models "
        "that are already dated. Emails, chat messages and social posts were not studied. *Confounded sources.* Genre, "
        "collection method and model generation change together, and the abstract file does not record which model wrote each "
        "text. *Evasion and mixed authorship.* We did not evaluate paraphrased or edited machine text, or documents written "
        "jointly by a person and a model. In an informal probe with AI-written passages, two of eight in "
        "everyday formats were flagged, five fell in the “cannot tell” band and one was judged human. Five written to imitate "
        "people were all judged human, while the opening of *Pride and Prejudice* was flagged as AI."
    )
    paper.paragraph(
        "*Reuse of the test set.* Several design choices, among them tree depth, the word-evidence measurement and the weighting "
        "scheme, were made after comparing results on the held-out texts. The headline test figures are therefore probably "
        f"somewhat optimistic. The cross-validated accuracy on study texts ({pct(m['model_comparison']['boosted']['cv_accuracy'])}) "
        "is close to them, which suggests the bias is modest. *Instruments.* Passage intervals ignore model uncertainty, the "
        "sentence splitter breaks after abbreviations, and the two sentence-shape measurements still correlate with passage "
        f"length (*r* = {corr['avg_sentence_length']:.2f} and {corr['sentence_length_sd']:.2f}) because passages end at sentence "
        "boundaries."
    )
    paper.paragraph(
        "*Comparison.* Detectors that draw on language models report far higher figures on their own benchmarks (Ghostbuster, "
        "for instance, an F1 score of 99.0 [@ghostbuster]). Those figures come from other data, though, and we did not run those "
        "systems on our split. What this project offers instead is a score that can be taken apart, with its failures reported "
        "beside it."
    )


def conclusion(paper: Paper, m: dict, facts: dict) -> None:
    accuracy = m["evaluation"]["text_level"]["confusion"]["accuracy"]
    studied = sum(m["evaluation"]["by_source"][k]["balanced_accuracy"] for k in KINDS) / len(KINDS)
    unseen = sum(m["evaluation"]["unseen_source"][k]["balanced_accuracy"] for k in KINDS) / len(KINDS)
    paper.section_heading("V", "Conclusion")
    paper.paragraph(
        "On the first question, countable features of short passages do carry information about who wrote them, although only "
        "everyday-word evidence separates the groups by a large margin. Together they reach "
        f"{pct(accuracy)} accuracy on texts like those studied, with probabilities that can be taken close to face value and "
        "explanations that add up. On the second, the gaps often do not point the same way: "
        f"{facts['reversing']} of 18 measurements reverse between genres. On the third, mean balanced accuracy on kinds of "
        f"writing never studied falls from {pct(studied)} to {pct(unseen)}, at worst to chance, and careful human prose is the "
        "writing most likely to be flagged. A score of this kind belongs in a conversation, not in a verdict. Next steps are to "
        "test current models and paraphrased text, to collect student writing with consent from local classrooms, to study "
        "English written by Urdu speakers, to measure rhythm over whole documents, and to ask whether the explanations help "
        "people judge better, as GLTR’s study did for its visual aid [@gltr]."
    )
    paper.section_heading("", "Acknowledgment")
    paper.paragraph(
        "The authors thank Miss Samra Hassan, instructor of the Probability and Statistics course, in which this project was carried "
        "out."
    )


def build() -> Path:
    model, example = load()
    facts = check_claims(model)
    paper = Paper(Citations(REFERENCES))
    front_matter(paper, model, facts)
    introduction(paper, model)
    related_work(paper)
    methodology_overview(paper)
    data(paper, model)
    method(paper, model)
    results(paper, model, example, facts)
    discussion(paper, model)
    conclusion(paper, model, facts)
    paper.reference_list()
    paper.balance_last_page()
    unused = paper.citations.unused()
    if unused:
        raise SystemExit(f"References never cited: {unused}")
    paper.save(OUTPUT, TITLE, AUTHOR, "Probability and Statistics course project, Fall 2026")
    print(f"wrote {OUTPUT.name}: {len(paper.citations.order)} references")
    return OUTPUT


if __name__ == "__main__":
    build()
