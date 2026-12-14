"""Draw the report's figures from the trained model, so every plotted number is the one the app uses.

Run from the project root:  backend\\.venv\\Scripts\\python docs\\report\\make_figures.py
Writes PNG files to docs/report/figures/.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.model_store import ModelStore  # noqa: E402
from app.features.catalog import FEATURE_FAMILIES, FEATURE_INFO  # noqa: E402

OUT = Path(__file__).resolve().parent / "figures"
MODEL_PATH = ROOT / "backend" / "models" / "model.json"

# Two column widths of the IEEE A4 conference layout, in inches.
COLUMN = 3.45
PAGE = 7.1

# Blue = human, orange = AI, in every figure (validated for colour-blind separation); line styles and markers repeat the
# distinction so the figures survive black-and-white printing.
HUMAN, AI = "#2a78d6", "#eb6834"
INK, MUTED, GRID, NEUTRAL = "#1a1a19", "#6b6a66", "#e1e0d9", "#f0efec"

KIND_LABELS = {
    "kaggle-abstracts": "Abstracts",
    "hc3-finance": "Finance",
    "hc3-medicine": "Medicine",
    "hc3-open_qa": "Open Q&A",
    "hc3-reddit_eli5": "Reddit",
    "hc3-wiki_csai": "CS wiki",
    "llmgen-essay": "Essays",
    "llmgen-reuters": "News",
    "llmgen-wp": "Stories",
}
LABELS = {info["name"]: info["label"] for info in FEATURE_INFO}
LABELS["conjunction_starts"] = "Opens with And/But/So"
LABELS["semicolons_dashes"] = "Semicolons, typed dashes"
LABELS["lowercase_starts"] = "Lower-case starts"


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.edgecolor": "#9a988f",
        "axes.linewidth": 0.6,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "savefig.dpi": 400,
        "figure.dpi": 150,
    })


def despine(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)
    print(f"wrote {name}")


# ------------------------------------------------------------------------------------------------------ Fig. 1
def pipeline(model: dict) -> None:
    fig = plt.figure(figsize=(PAGE, 1.48))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 710)
    ax.set_ylim(0, 146)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, text: str, fill: str = "white", bold: str | None = None) -> None:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=5", linewidth=0.8, edgecolor="#55534e", facecolor=fill))
        if bold:
            ax.text(x + w / 2, y + h - 12, bold, ha="center", va="center", fontsize=8.6, fontweight="bold")
            ax.text(x + w / 2, y + (h - 18) / 2, text, ha="center", va="center", fontsize=7.8, linespacing=1.3)
        else:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.8, linespacing=1.3)

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7, linewidth=0.8, color="#55534e", shrinkA=0, shrinkB=0))

    width, gap, y, h = 86, 16, 78, 64
    xs = [2 + i * (width + gap) for i in range(7)]
    steps = [
        ("Input", "pasted text,\nPDF or Word\nfile"),
        ("Passages", f"whole sentences,\nat least {model['settings']['passage_words']}\nwords each"),
        ("Measure", "18 numbers\nper passage\n(Table III)"),
        ("Classify", f"{model['boosted']['max_iter']} boosted\ntrees, depth {model['boosted']['max_depth']}\n(log-odds)"),
        ("Aggregate", "mean log-odds\nover passages,\nt interval"),
        ("Calibrate", "Platt scaling\nof the score\n$az + b$"),
        ("Report", "P(AI) and a\nthree-way\nverdict"),
    ]
    for x, (title, body) in zip(xs, steps, strict=True):
        box(x, y, width, h, body, bold=title)
    for x in xs[:-1]:
        arrow((x + width, y + h / 2), (x + width + gap, y + h / 2))

    # Supporting parts, below the steps they feed or explain.
    box(xs[1] - 8, 8, width + 124, 42, "word tables learned from study texts only\n(word evidence cross-fitted over 5 folds)", fill=NEUTRAL)
    arrow((xs[2] + width / 2, 50), (xs[2] + width / 2, y))
    box(xs[3] + 6, 8, width + 58, 42, "Shapley values split each\npassage score into 18 shares", fill=NEUTRAL)
    arrow((xs[3] + width / 2, y), (xs[3] + width / 2, 50))
    box(xs[5] + 8, 3, width * 2 + gap - 8, 52, "below 35%: likely human\n35% to 65%: cannot tell\nabove 65%: likely AI", fill=NEUTRAL)
    arrow((xs[6] + width / 2, y), (xs[6] + width / 2, 55))
    save(fig, "fig1_pipeline.png")


# ------------------------------------------------------------------------------------------------------ Fig. 2
def word_evidence(model: dict) -> None:
    hist = model["histograms"]["word_evidence"]
    edges = np.array(hist["edges"])
    fig, ax = plt.subplots(figsize=(COLUMN, 1.95), layout="constrained")
    grid = np.linspace(edges[0], edges[-1], 400)
    for group, colour, line, hatch, label in (("human", HUMAN, "-", None, "Human"), ("ai", AI, "--", "////", "AI")):
        ax.stairs(hist[group], edges, fill=True, color=colour, alpha=0.18, linewidth=0)
        ax.stairs(hist[group], edges, color=colour, linewidth=0.5, hatch=hatch, alpha=0.55)
        fit = next(f for f in model["distribution_fits"]["word_evidence"][group]["fits"] if f["family"] == "normal")
        mean, std = fit["params"]["mean"], fit["params"]["std"]
        density = np.exp(-0.5 * ((grid - mean) / std) ** 2) / (std * np.sqrt(2 * np.pi))
        shown_mean = f"{mean:+.3f}".replace("-", "\N{MINUS SIGN}")
        ax.plot(grid, density, color=colour, linestyle=line, linewidth=1.5, label=f"{label} (normal fit, mean {shown_mean})")
    d = model["hypothesis_tests"]["word_evidence"]["cohens_d"]
    ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
    ax.text(0.99, 0.62, f"Cohen's $d$ = {abs(d):.2f}", transform=ax.transAxes, ha="right", va="top")
    ax.set_xlabel("Everyday-word evidence per passage (positive leans AI)")
    ax.set_ylabel("Probability density")
    ax.legend(loc="upper right", handlelength=1.8)
    despine(ax)
    save(fig, "fig2_word_evidence.png")


# ------------------------------------------------------------------------------------------------------ Fig. 3
def reverses(effects: dict) -> bool:
    """A measurement reverses when it leans clearly (|d| > 0.1) toward humans in one kind and toward AI in another."""
    values = effects.values()
    return any(v > 0.1 for v in values) and any(v < -0.1 for v in values)


def effect_heatmap(model: dict) -> None:
    kinds = list(KIND_LABELS)
    features = [name for family in FEATURE_FAMILIES for name in family["features"]]
    table = np.array([[model["hypothesis_tests"][f]["cohens_d"]] + [model["effects_by_source"][f][k] for k in kinds] for f in features])
    cmap = LinearSegmentedColormap.from_list("lean", [AI, NEUTRAL, HUMAN])
    cmap.set_under(AI)
    cmap.set_over(HUMAN)
    columns = ["All"] + [KIND_LABELS[k] for k in kinds]

    fig = plt.figure(figsize=(PAGE, 3.3))
    ax = fig.add_axes((0.205, 0.02, 0.675, 0.865))
    n_rows, n_cols = table.shape
    positions = np.arange(n_cols, dtype=float)
    positions[1:] += 0.22  # a gap sets the pooled column apart
    limit = 1.2
    for j, x in enumerate(positions):
        for i in range(n_rows):
            value = table[i, j]
            strength = np.clip(value / limit, -1, 1)
            colour = cmap(0.5 + strength / 2)
            ax.add_patch(Rectangle((x + 0.02, i + 0.04), 0.96, 0.92, facecolor=colour, edgecolor="none"))
            text = f"{value:+.2f}".replace("-", "−")
            if abs(value) < 0.005:
                text = "0.00"
            ax.text(x + 0.5, i + 0.5, text, ha="center", va="center", fontsize=7.3,
                    color="white" if abs(value) > 0.8 else INK)
    ax.set_xlim(0, positions[-1] + 1)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks(positions + 0.5, columns)
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="x", labelsize=7.3)  # column names must not touch
    labels = [LABELS[f] + (" †" if reverses(model["effects_by_source"][f]) else "") for f in features]
    ax.set_yticks(np.arange(n_rows) + 0.5, labels)
    for spine in ax.spines.values():
        spine.set_visible(False)
    start = 0
    for family in FEATURE_FAMILIES:
        end = start + len(family["features"])
        if end < n_rows:
            ax.plot([0, positions[-1] + 1], [end, end], color="white", linewidth=2.2, solid_capstyle="butt")
            ax.plot([0, positions[-1] + 1], [end, end], color="#8d8b83", linewidth=0.5)
        fig.text(0.886, ax.get_position().y1 - (start + end) / 2 / n_rows * ax.get_position().height, family["label"],
                 rotation=0, ha="left", va="center", fontsize=7.5, color=MUTED)
        start = end
    fig.text(0.19, 0.955, "Cohen's $d$ (human minus AI):", ha="left", va="center", fontsize=8.2)
    for x_pos, colour, text in ((0.39, HUMAN, "higher in human passages (+)"), (0.61, AI, "higher in AI passages (−)")):
        fig.patches.append(Rectangle((x_pos, 0.945), 0.014, 0.02, transform=fig.transFigure, facecolor=colour, edgecolor="none"))
        fig.text(x_pos + 0.019, 0.955, text, ha="left", va="center", fontsize=8.2)
    fig.text(0.835, 0.955, "† sign reverses", ha="left", va="center", fontsize=8.2)
    save(fig, "fig3_effects.png")


# ------------------------------------------------------------------------------------------------------ Fig. 4
def roc(model: dict) -> None:
    fig, ax = plt.subplots(figsize=(COLUMN, 2.25), layout="constrained")
    for key, label, line, colour in (("text_level", "Whole texts", "-", INK), ("length_matched", "40–60-word passages", "--", "#7a786f")):
        block = model["evaluation"][key]
        ax.plot(block["roc"]["fpr"], block["roc"]["tpr"], linestyle=line, color=colour, linewidth=1.6,
                label=f"{label}: AUC {block['auc']:.3f} ({block['auc_ci_low']:.3f}–{block['auc_ci_high']:.3f})")
    ax.plot([0, 1], [0, 1], linestyle=":", color="#b4b2aa", linewidth=1.0, label="Chance: AUC 0.500")
    text = model["evaluation"]["text_level"]
    fpr_point, tpr_point = 1 - text["specificity"], text["recall"]
    ax.plot(fpr_point, tpr_point, "o", color="white", markeredgecolor=INK, markeredgewidth=1.4, markersize=5.5)
    ax.annotate("0.5 threshold", (fpr_point, tpr_point), xytext=(0.2, 0.893), textcoords="data", fontsize=8, va="center",
                arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.6})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False-positive rate (human flagged as AI)")
    ax.set_ylabel("True-positive rate (AI caught)")
    ax.grid(True)
    ax.legend(loc="lower right", labelspacing=0.2, borderaxespad=0.2, handlelength=1.6, fontsize=7.6)
    despine(ax)
    save(fig, "fig4_roc.png")


# ------------------------------------------------------------------------------------------------------ Fig. 5
def reliability(model: dict) -> None:
    bins = [b for b in model["calibration"]["reliability"] if b["count"]]
    predicted = [b["mean_predicted"] for b in bins]
    observed = [b["observed"] for b in bins]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(COLUMN, 2.45), layout="constrained", sharex=True,
                                      gridspec_kw={"height_ratios": [3.0, 1.0]})
    top.plot([0, 1], [0, 1], linestyle="--", color="#a3a198", linewidth=1.0, label="Perfect calibration")
    after = model["calibration"]["test_after"]
    top.plot(predicted, observed, "-o", color=INK, linewidth=1.3, markersize=4.5, markerfacecolor="white", markeredgewidth=1.2,
             label=f"Calibrated score (ECE {after['ece']:.3f})")
    top.set_ylim(0, 1)
    top.set_ylabel("Observed share of AI")
    top.grid(True)
    top.legend(loc="upper left")
    centres = [(b["low"] + b["high"]) / 2 for b in bins]
    counts = [b["count"] for b in bins]
    bottom.bar(centres, counts, width=0.085, color="#b9b7ae")
    for x, n in zip(centres, counts, strict=True):
        bottom.text(x, n + 60, f"{n:,}", ha="center", va="bottom", fontsize=6.8, color=MUTED)
    bottom.set_ylim(0, max(counts) * 1.32)
    bottom.set_xlim(0, 1)
    bottom.set_xlabel("Predicted probability of AI (10 bins)")
    bottom.set_ylabel("Texts")
    for ax in (top, bottom):
        despine(ax)
    save(fig, "fig5_reliability.png")


# ------------------------------------------------------------------------------------------------------ Fig. 6
def unseen(model: dict) -> None:
    studied = model["evaluation"]["by_source"]
    never = model["evaluation"]["unseen_source"]
    order = sorted(KIND_LABELS, key=lambda k: never[k]["balanced_accuracy"])
    fig, ax = plt.subplots(figsize=(COLUMN, 2.25), layout="constrained")
    ax.axvline(0.5, color="#a3a198", linestyle="--", linewidth=0.9)
    ax.text(0.497, -0.7, "chance", fontsize=7.5, color=MUTED, ha="right", va="center")
    for row, kind in enumerate(order):
        a, b = studied[kind]["balanced_accuracy"], never[kind]["balanced_accuracy"]
        ax.plot([b, a], [row, row], color="#c9c7be", linewidth=2.4, zorder=1, solid_capstyle="butt")
        ax.text(max(a, b) + 0.015, row, f"{a * 100:.0f} / {b * 100:.0f}", va="center", ha="left", fontsize=7.5, color=MUTED,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=4)
    ax.scatter([studied[k]["balanced_accuracy"] for k in order], range(len(order)), marker="o", s=24, color=INK, zorder=3,
               label="Kind studied")
    ax.scatter([never[k]["balanced_accuracy"] for k in order], range(len(order)), marker="D", s=22, facecolor="white",
               edgecolor=INK, linewidth=1.1, zorder=3, label="Kind never studied")
    ax.set_yticks(range(len(order)), [KIND_LABELS[k] for k in order])
    ax.set_ylim(len(order) - 0.4, -1.0)
    ax.set_xlim(0.42, 1.09)
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0], ["50%", "60%", "70%", "80%", "90%", "100%"])
    ax.set_xlabel("Balanced accuracy on held-out texts")
    ax.grid(True, axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncols=2, handletextpad=0.3, columnspacing=1.2)
    despine(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig6_unseen.png")


# ------------------------------------------------------------------------------------------------------ Fig. 7
def example_texts() -> dict[str, str]:
    """The web app's two built-in examples: held-out HC3 test texts (CC BY-SA 4.0)."""
    source = (ROOT / "frontend" / "src" / "lib" / "examples.js").read_text(encoding="utf-8")
    found = {}
    for block in re.findall(r'key:\s*"(\w+)".*?text:\s*((?:"[^"]*"\s*\+?\s*)+)', source, flags=re.S):
        found[block[0]] = "".join(re.findall(r'"([^"]*)"', block[1]))
    return found


def waterfall(store: ModelStore) -> dict:
    text = example_texts()["ai"]
    score = store.scorer.score(text)
    ranked = sorted(score.mean_evidence.items(), key=lambda kv: -abs(kv[1]))
    top, rest = ranked[:7], ranked[7:]
    steps = [(LABELS[name], value) for name, value in top] + [(f"Other {len(rest)} measurements", sum(v for _, v in rest))]

    fig, ax = plt.subplots(figsize=(COLUMN, 2.35), layout="constrained")
    level = score.baseline_log_odds
    low = high = level
    rows = [("Typical passage (baseline)", None, level)]
    for label, value in steps:
        rows.append((label, value, level))
        level += value
        low, high = min(low, level), max(high, level)
    rows.append(("Raw score (mean log-odds)", None, level))
    span = high - low
    for i, (label, value, start) in enumerate(rows):
        if value is None:
            ax.plot([start, start], [i - 0.35, i + 0.35], color=INK, linewidth=2.0)
            ax.text(start + span * 0.03, i, f"{start:+.2f}".replace("-", "−"), va="center", ha="left", fontsize=7.8, fontweight="bold")
            continue
        colour = AI if value > 0 else HUMAN
        ax.barh(i, value, left=start, height=0.62, color=colour, hatch="////" if value > 0 else None, edgecolor="white", linewidth=0.3)
        end = start + value
        ax.text(max(start, end) + span * 0.03, i, f"{value:+.2f}".replace("-", "−"), va="center", ha="left", fontsize=7.8)
        ax.plot([end, end], [i + 0.31, i + 0.69], color="#9a988f", linewidth=0.5)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(min(low, 0) - span * 0.06, high + span * 0.2)
    ax.axvline(0, color="#a3a198", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Log-odds of AI (dashed line: even odds)")
    despine(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "fig7_waterfall.png")
    return {
        "words": sum(p.word_count for p in score.passages),
        "passages": len(score.passages),
        "baseline": score.baseline_log_odds,
        "raw": score.raw_log_odds,
        "calibrated": score.calibrated_log_odds,
        "probability": score.probability_ai,
        "top": [(name, value) for name, value in top],
        "sum_check": score.baseline_log_odds + sum(score.mean_evidence.values()) - score.raw_log_odds,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    model = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    store = ModelStore.load(MODEL_PATH)
    pipeline(model)
    word_evidence(model)
    effect_heatmap(model)
    roc(model)
    reliability(model)
    unseen(model)
    example = waterfall(store)
    human = store.scorer.score(example_texts()["human"], explain=False)
    example["human_example_probability"] = human.probability_ai
    (OUT / "example.json").write_text(json.dumps(example, indent=2), encoding="utf-8")
    print(json.dumps(example, indent=2))


if __name__ == "__main__":
    main()
