import { render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { realReport } from "../test/realReport.js";
import HowItWorks from "./HowItWorks.jsx";

// Rendered from the real trained model, so the page is checked against the numbers it will actually show.
const report = realReport();
const featureCount = report.features.length;
const pct = (x) => `${(x * 100).toFixed(1)}%`;

vi.mock("../api/ModelContext.jsx", () => ({ useModel: () => ({ status: "ready", report, reload: () => {} }) }));

const chapter = (id) => document.getElementById(id);

describe("How it works", () => {
  it("shows eight numbered chapters, each led by a plain-English takeaway", () => {
    render(<HowItWorks />);
    for (const id of ["data", "features", "describe", "test", "probability", "model", "accuracy", "limits"]) {
      const el = chapter(id);
      expect(el, id).toBeInTheDocument();
      expect(el.querySelector(".takeaway").textContent.length).toBeGreaterThan(30);
    }
  });

  it("offers a chapter strip that links to every chapter", () => {
    render(<HowItWorks />);
    const links = within(screen.getByRole("navigation", { name: "Chapters of the method" })).getAllByRole("link");
    expect(links).toHaveLength(8);
    expect(links.map((l) => l.getAttribute("href"))).toContain("#accuracy");
  });

  it("keeps the dense tables and grids collapsed until the reader asks", () => {
    render(<HowItWorks />);
    const details = [...document.querySelectorAll("details.disclosure")];
    expect(details.length).toBeGreaterThanOrEqual(9);
    expect(details.every((d) => !d.hasAttribute("open"))).toBe(true);
  });

  it("states the headline numbers from the model", () => {
    render(<HowItWorks />);
    const ev = report.evaluation;
    expect(chapter("accuracy").querySelector(".takeaway").textContent).toContain(pct(ev.text_level.confusion.accuracy));
    expect(chapter("accuracy").textContent).toContain(pct(ev.length_matched.balanced_accuracy));
    expect(chapter("data").textContent).toContain(report.split.train_rows.toLocaleString());
    expect(chapter("data").textContent).toContain(report.split.test_rows.toLocaleString());
  });

  it("explains the length gap where it is largest", () => {
    const original = report.length_confound.text_word_count_by_source;
    report.length_confound.text_word_count_by_source = {
      "kaggle-abstracts": { human: { mean: 284.4 }, ai: { mean: 47.2 } },
      "hc3-finance": { human: { mean: 184 }, ai: { mean: 212 } },
    };
    render(<HowItWorks />);
    const callout = chapter("data").querySelector(".callout");
    expect(callout.textContent).toContain("In academic abstracts, human texts average 284 words and AI texts 47");
    report.length_confound.text_word_count_by_source = original;
  });

  it("names every measurement once, grouped in families, with its formula tucked away", () => {
    render(<HowItWorks />);
    const section = chapter("features");
    expect(section.querySelector("h3").textContent).toBe(`${featureCount} things measured in every passage`);
    expect(section.querySelectorAll(".fgrid li")).toHaveLength(featureCount);
    expect(within(section).getByText("Family one")).toBeInTheDocument();
    expect(section.querySelectorAll("details tbody tr")).toHaveLength(featureCount);
  });

  it("charts only the clearest gaps in the comparison, and keeps the rest one click away", () => {
    render(<HowItWorks />);
    expect(chapter("describe").querySelectorAll(".mini-card")).toHaveLength(6);
    expect(chapter("describe").querySelectorAll(".mini-card table")).toHaveLength(0);
    expect(chapter("describe").querySelectorAll("details .box-grid figure")).toHaveLength(featureCount);
  });

  it("ranks every measurement by effect size and corrects for the number of tests", () => {
    render(<HowItWorks />);
    const section = chapter("test");
    expect(section.querySelectorAll(".bars-row")).toHaveLength(featureCount);
    const sizes = [...section.querySelectorAll(".bars-value")].map((el) => Math.abs(Number(el.textContent.replace("−", "-"))));
    expect(sizes).toEqual([...sizes].sort((a, b) => b - a)); // largest gap first
    expect(section.textContent).toContain(`${featureCount} tests at 5%`);
  });

  it("shows where a gap flips direction between kinds of writing", () => {
    render(<HowItWorks />);
    const section = chapter("test");
    if (Object.keys(report.effects_by_source ?? {}).length === 0) return; // a model trained on one kind of writing has nothing to compare
    expect(within(section).getByText("Does a gap point the same way in every kind of writing?")).toBeInTheDocument();
    expect(section.querySelectorAll("table.effects tbody tr")).toHaveLength(featureCount);
    expect(section.querySelector("table.effects").textContent).toMatch(/Flips|Yes/);
  });

  it("shows Bayes' theorem as one worked equation with real numbers", () => {
    render(<HowItWorks />);
    const eq = chapter("probability").querySelector(".equation-line");
    expect(eq.querySelectorAll(".eq-term")).toHaveLength(4);
    const posteriors = Object.values(report.single_feature_bayes).filter((b) => b.posterior !== null).map((b) => b.posterior.toFixed(3));
    expect(posteriors).toContain(eq.querySelector(".eq-result").textContent.replace("P(A | F)", ""));
  });

  it("shows the everyday words that lean most toward AI and toward human", () => {
    render(<HowItWorks />);
    const section = chapter("probability");
    const rows = report.word_table.rows;
    expect(within(section).getByText("Leans AI most")).toBeInTheDocument();
    expect(section.querySelectorAll(".wordtable tbody tr")).toHaveLength(16);
    expect(section.querySelector(".wordtable").textContent).toContain(rows[0].word);
    expect(section.querySelector(".wordtable").textContent).toContain(rows[rows.length - 1].word);
  });

  it("compares the three models and says which one scores", () => {
    render(<HowItWorks />);
    const section = chapter("model");
    const mc = report.model_comparison;
    expect(section.querySelector(".takeaway").textContent).toContain(pct(mc.naive_bayes.cv_accuracy));
    expect(section.querySelector(".takeaway").textContent).toContain(pct(mc.boosted.cv_accuracy));
    expect(section.querySelectorAll(".model-bars")).toHaveLength(3);
    expect(section.querySelectorAll(".model-bars .pair-row")).toHaveLength(9);
    expect([...section.querySelectorAll(".model-bars .pair-win")].every((el) => el.textContent.includes("Boosted trees"))).toBe(true);
  });

  it("shows accuracy for every kind of writing the model was tested on", () => {
    const original = { by: report.evaluation.by_source, unseen: report.evaluation.unseen_source, split: report.split.by_source };
    report.evaluation.by_source = {
      "kaggle-abstracts": { n: 900, n_human: 450, n_ai: 450, accuracy: 0.9, recall: 0.92, specificity: 0.88, balanced_accuracy: 0.9, auc: 0.95 },
      "hc3-reddit_eli5": { n: 700, n_human: 350, n_ai: 350, accuracy: 0.72, recall: 0.8, specificity: 0.64, balanced_accuracy: 0.72, auc: 0.8 },
    };
    report.evaluation.unseen_source = {
      "kaggle-abstracts": { n: 900, accuracy: 0.5, recall: 0.5, specificity: 0.5, balanced_accuracy: 0.5, auc: 0.4, study_texts: 90 },
      "hc3-reddit_eli5": { n: 700, accuracy: 0.66, recall: 0.7, specificity: 0.62, balanced_accuracy: 0.66, auc: 0.7, study_texts: 100 },
    };
    report.split.by_source = { "kaggle-abstracts": { train: 100, test: 900 }, "hc3-reddit_eli5": { train: 90, test: 700 } };
    render(<HowItWorks />);
    const section = chapter("accuracy");
    expect(within(section).getByText("Does it work on every kind of writing?")).toBeInTheDocument();
    expect(section.textContent).toContain("Casual Reddit explanations");
    expect(section.textContent).toContain("It is weakest on casual reddit explanations (72.0%)");
    expect(within(section).getByText("And on a kind of writing it has never studied?")).toBeInTheDocument();
    expect(section.querySelectorAll(".duo-row")).toHaveLength(2);
    expect(section.querySelector(".takeaway").textContent).toContain("falls to about 58.0%"); // the mean of 50% and 66%
    expect(section.textContent).toContain("Academic abstracts is hardest to transfer to (50.0%)");
    report.evaluation.by_source = original.by;
    report.evaluation.unseen_source = original.unseen;
    report.split.by_source = original.split;
  });

  it("states the limits plainly, including that only English is judged", () => {
    render(<HowItWorks />);
    const limits = chapter("limits").textContent;
    expect(limits).toContain("English");
    expect(limits).toContain("Emails, chat messages and social posts"); // the kinds of writing the model has NOT studied
    expect(limits).not.toContain("Essays, emails or stories may be judged poorly"); // essays and stories are studied now
    expect(limits).toContain("never proof");
    expect(limits).toContain(`${Object.keys(report.split.by_source).length} kinds of writing`);
  });

  it("ranks the measurements by how much the model relies on them", () => {
    render(<HowItWorks />);
    const bars = chapter("accuracy").querySelectorAll("details .bars-row");
    expect(bars).toHaveLength(featureCount);
  });
});
