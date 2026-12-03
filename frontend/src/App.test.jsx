import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "./api/client.js";
import App from "./App.jsx";

const NAMES = [
  "avg_sentence_length", "sentence_length_sd", "avg_word_length", "vocabulary_variety",
  "punctuation_per_100_words", "word_surprisal", "contractions", "word_evidence",
];
const EVIDENCE = [0.9, -0.6, 0.4, 0.3, -0.2, 0.15, 0.02, 1.13]; // sums to 2.1
const histogram = { edges: [0, 1, 2, 3, 4], human: [0.1, 0.3, 0.4, 0.2], ai: [0.2, 0.4, 0.3, 0.1] };
const direction = (e) => (Math.abs(e) < 0.05 ? "neutral" : e > 0 ? "ai" : "human");

const report = {
  settings: { min_words: 20, passage_words: 40 },
  features: NAMES.map((name, i) => ({ name, label: `Label ${name}`, unit: "units", formula: "f", idea: "i", family: i < 4 ? "shape" : "words" })),
  feature_families: [
    { key: "shape", label: "Sentence shape", features: NAMES.slice(0, 4) },
    { key: "words", label: "Word choice", features: NAMES.slice(4) },
  ],
  histograms: Object.fromEntries(NAMES.map((n) => [n, histogram])),
  word_table: { rows: Array.from({ length: 131 }, (_, i) => ({ word: `w${i}`, human_per_10k: 1, ai_per_10k: 2, evidence: 0.5 })) },
  evaluation: { text_level: { n: 3954, confusion: { accuracy: 0.894 } } },
};

const TEXT = "First passage of the text. It has several words in it. Second passage of the text follows here with more words.";

const passage = (start, end, words, probability, logOdds, evidence) => ({
  start, end, word_count: words, probability_ai: probability, log_odds: logOdds,
  features: Object.fromEntries(NAMES.map((n, i) => [n, 2 + i])),
  evidence: Object.fromEntries(NAMES.map((n, i) => [n, evidence[i]])),
});

const result = {
  word_count: 21,
  sentence_count: 3,
  features: Object.fromEntries(NAMES.map((n) => [n, 2.5])),
  score: {
    probability_ai: 0.82, percent: 82, raw_probability_ai: 0.85, verdict: "likely_ai", verdict_label: "Likely AI-generated",
    interval: { low: 0.7, high: 0.93 }, bands: { likely_human_below: 0.35, likely_ai_above: 0.65 },
  },
  passages: [
    passage(0, 52, 10, 0.9, 2.4, [1.5, 0, 0.6, 0.2, 0, 0.1, 0, 0]),
    passage(53, TEXT.length, 11, 0.3, -0.9, [0, -1.2, 0, 0, -0.4, 0, 0.03, 0.7]),
  ],
  explanation: {
    prior_ai: 0.5, baseline_log_odds: 0,
    contributions: NAMES.map((feature, i) => ({ feature, value: 2.5, evidence: EVIDENCE[i], direction: direction(EVIDENCE[i]), human_mean: 1.5, ai_mean: 2.5 })),
    families: [{ key: "shape", label: "Sentence shape", evidence: 1.0 }, { key: "words", label: "Word choice", evidence: 1.1 }, { key: "voice", label: "Voice", evidence: 0.01 }],
    posterior_log_odds: 2.1, calibrated_log_odds: 1.5,
    calibration: { slope: 0.7, intercept: 0.03 }, probability_ai: 0.82, n_passages: 2,
  },
  words: {
    ai: [{ word: "important", count: 2, evidence: 0.83, share: 0.08 }, { word: "can", count: 1, evidence: 0.4, share: 0.02 }],
    human: [{ word: "i", count: 1, evidence: -0.6, share: -0.03 }],
    other_share: -0.01, vocabulary_words: 9, total_words: 21,
  },
  narrative: NAMES.map((n) => ({ feature: n, label: `Label ${n}`, direction: "ai", text: `Narrative for ${n}` })),
  prior_sensitivity: [{ prior_ai: 0.1, probability_ai: 0.4 }, { prior_ai: 0.5, probability_ai: 0.82 }, { prior_ai: 0.9, probability_ai: 0.97 }],
  warnings: [{ code: "short_text", message: "Only 21 words, so treat the score loosely." }],
  reliability: {
    length_matched: { balanced_accuracy: 0.77, specificity: 0.6, recall: 0.94, auc: 0.88, band: [40, 60], n: 2570 },
    text_level: { accuracy: 0.83, auc: 0.92, n: 1188, recall: 0.9, specificity: 0.8 },
  },
  model: { trained_at: "2026-11-09T00:00:00", source_name: "test-corpus", train_rows: 100 },
  disclaimer: "This score is a statistical estimate, not proof.",
  timings_ms: { passages: 0.4, features: 26, evidence: 4, calibration: 0.1, total: 31 },
};

vi.mock("./api/ModelContext.jsx", () => ({
  useModel: () => ({ status: "ready", report }),
  ModelProvider: ({ children }) => children,
}));
vi.mock("./method/HowItWorks.jsx", () => ({ default: () => <section id="how-it-works"><h2>How it works</h2></section> }));
vi.mock("./api/client.js", async (importOriginal) => ({ ...(await importOriginal()), createAnalysis: vi.fn(), createExtraction: vi.fn() }));
const { createAnalysis, createExtraction } = await import("./api/client.js");

const renderApp = () => render(<App stageMs={0} finishMs={0} />);
const fileInput = (container) => container.querySelector('input[type="file"]');
const pdf = (name = "report.pdf", size = 1000) => {
  const file = new File(["%PDF-"], name, { type: "application/pdf" });
  Object.defineProperty(file, "size", { value: size });
  return file;
};
const typeText = (value) => fireEvent.change(screen.getByLabelText("Text to analyze"), { target: { value } });

describe("the one-page flow", () => {
  beforeEach(() => vi.clearAllMocks());

  describe("input screen", () => {
    it("keeps Analyze disabled until there is text", async () => {
      renderApp();
      const button = screen.getByRole("button", { name: "Analyze" });
      expect(button).toBeDisabled();
      await userEvent.type(screen.getByLabelText("Text to analyze"), "hello");
      expect(button).toBeEnabled();
    });

    it("keeps the landing page to the essentials, with no small print around the text box", () => {
      renderApp();
      expect(document.querySelector("footer")).toBeNull();
      expect(screen.queryByText(/Private by design/)).not.toBeInTheDocument();
      expect(screen.queryByText(/texts it had never seen/)).not.toBeInTheDocument();
    });

    it("fills the box with an example text when one is picked", async () => {
      renderApp();
      await userEvent.click(screen.getByRole("button", { name: "a ChatGPT answer" }));
      expect(screen.getByLabelText("Text to analyze").value).toMatch(/^There are many reasons why vehicles/);
      expect(screen.getByRole("button", { name: "Analyze" })).toBeEnabled();
      await userEvent.click(screen.getByRole("button", { name: "a person's answer" }));
      expect(screen.getByLabelText("Text to analyze").value).toMatch(/^If you have a pot of boiling water/);
    });

    it("tells the user how many more words are needed", async () => {
      renderApp();
      await userEvent.type(screen.getByLabelText("Text to analyze"), "only a few words");
      expect(screen.getByText(/16 more words needed/)).toBeInTheDocument();
    });
  });

  describe("pasting a text", () => {
    it("goes through the processing screen to the results, swapping screens in place", async () => {
      createAnalysis.mockResolvedValue(result);
      renderApp();
      typeText(TEXT);
      await userEvent.click(screen.getByRole("button", { name: "Analyze" }));

      expect(screen.queryByLabelText("Text to analyze")).not.toBeInTheDocument(); // the input screen is gone
      expect(await screen.findByRole("heading", { name: "Likely AI-generated" }, { timeout: 4000 })).toBeInTheDocument();
      expect(screen.getByRole("img", { name: /82% estimated chance/ })).toBeInTheDocument();
      expect(screen.getByText(/texts it had never seen, this tool was right/).textContent).toContain("83%");
      expect(document.querySelectorAll("mark.passage")).toHaveLength(2);
      expect(screen.queryByRole("heading", { name: "Why this score" })).not.toBeInTheDocument(); // the math waits until asked
      expect(createAnalysis).toHaveBeenCalledWith(TEXT, null, expect.any(AbortSignal));
    });

    const showResults = async (response = result, heading = "Likely AI-generated") => {
      createAnalysis.mockResolvedValue(response);
      renderApp();
      typeText(TEXT);
      await userEvent.click(screen.getByRole("button", { name: "Analyze" }));
      await screen.findByRole("heading", { name: heading }, { timeout: 4000 });
    };
    const openMath = () => userEvent.click(screen.getByRole("button", { name: "Show the math behind this score" }));

    it("keeps the statistics folded away until asked, and has no math labs", async () => {
      await showResults();
      expect(screen.queryByRole("heading", { name: "How it works" })).not.toBeInTheDocument();
      await openMath();
      expect(screen.getByRole("heading", { name: "Why this score" })).toBeInTheDocument();
      expect(screen.getByRole("heading", { name: "How it works" })).toBeInTheDocument(); // still on the same screen
      expect(screen.getByRole("button", { name: "Hide the math" })).toHaveAttribute("aria-expanded", "true");
      expect(screen.queryByRole("heading", { name: "Play with the math" })).not.toBeInTheDocument();
      expect(screen.queryByRole("link", { name: "Math labs" })).not.toBeInTheDocument();
    });

    it("lists every passage beside the text, so one can be picked from the list", async () => {
      await showResults();
      const list = screen.getByRole("list", { name: "Passages" });
      const items = within(list).getAllByRole("button");
      expect(items.map((b) => b.textContent)).toEqual(["Passage 190%", "Passage 230%"]);
      await userEvent.click(items[1]);
      expect(screen.getByRole("region", { name: "Why passage 2 scored 30.0%" })).toBeInTheDocument();
      expect(items[1]).toHaveAttribute("aria-pressed", "true");
    });

    it("sums up what moved the score, one bar per family of measurements", async () => {
      await showResults();
      const summary = document.getElementById("summary");
      expect(within(summary).getByText("What moved the score")).toBeInTheDocument();
      expect(summary.querySelectorAll(".families-row")).toHaveLength(3);
      expect(summary.querySelector(".families-row").textContent).toContain("Sentence shape");
      expect(summary.querySelector(".families-row").textContent).toContain("toward AI");
      expect(summary.querySelectorAll(".families-row")[2].textContent).toContain("no push"); // 0.01 log-odds is not a push toward either side
    });

    it("explains one passage when it is selected, and puts it away again", async () => {
      await showResults();
      expect(screen.queryByRole("region", { name: /Why passage/ })).not.toBeInTheDocument();
      await userEvent.click(screen.getByRole("button", { name: /Passage 2: 30% chance of AI/ }));
      const panel = screen.getByRole("region", { name: "Why passage 2 scored 30.0%" });
      const reasons = within(panel).getAllByRole("listitem");
      expect(reasons).toHaveLength(3); // -1.2, +0.7 and -0.4; the 0.03 is too small to name
      expect(reasons[0].textContent).toContain("Label sentence_length_sd");
      expect(reasons[0].textContent).toContain("toward human");
      expect(reasons[1].textContent).toContain("toward AI");
      await userEvent.click(screen.getByRole("button", { name: /Passage 2: 30% chance of AI/ }));
      expect(screen.queryByRole("region", { name: /Why passage/ })).not.toBeInTheDocument();
    });

    it("can be operated from the keyboard", async () => {
      await showResults();
      screen.getByRole("button", { name: /Passage 1: 90% chance of AI/ }).focus();
      await userEvent.keyboard("{Enter}");
      expect(screen.getByRole("region", { name: "Why passage 1 scored 90.0%" })).toBeInTheDocument();
    });

    it("shows the strongest evidence first and folds the rest until asked", async () => {
      await showResults();
      await openMath();
      const ledger = document.querySelector(".ledger");
      const labels = () => [...ledger.querySelectorAll(".ledger-row .ledger-label strong")].map((el) => el.textContent);
      expect(labels()).toEqual([
        "A typical passage", "Label word_evidence", "Label avg_sentence_length", "Label sentence_length_sd", "Label avg_word_length",
        "Label vocabulary_variety", "Label punctuation_per_100_words", "2 smaller measurements", "Total evidence",
      ]);
      expect(ledger.querySelector(".ledger-total .ledger-value").textContent).toContain("+2.10");
      await userEvent.click(within(ledger).getByRole("button", { name: "Show all 8 measurements" }));
      expect(labels()).toHaveLength(10); // start + 8 measurements + total
      expect(ledger.querySelector(".ledger-total .ledger-value").textContent).toContain("+2.10"); // the same total either way
    });

    it("names the everyday words that leaned each way", async () => {
      await showResults();
      await openMath();
      const card = document.getElementById("words");
      expect(within(card).getByRole("heading", { name: "Everyday words" })).toBeInTheDocument();
      expect(card.querySelector(".takeaway").textContent).toBe("“important” and “can” are more common in AI text; “i” in human text.");
      expect(card.querySelectorAll(".word-chip-ai")).toHaveLength(2);
      expect(card.querySelector(".word-chip-ai").textContent).toContain("×2");
      expect(card.querySelectorAll(".word-chip-human")).toHaveLength(1);
      expect(card.textContent).toContain("9 of this text's 21 words are in the table of 131 everyday words");
    });

    it("charts the measurements that mattered most and lists them all on request", async () => {
      await showResults();
      const card = document.getElementById("measurements");
      expect(card.querySelectorAll(".feature-card")).toHaveLength(6);
      expect(card.querySelector(".feature-card h4").textContent).toBe("Label word_evidence"); // the strongest evidence leads
      expect(card.querySelectorAll("details tbody tr:not(.family-row)")).toHaveLength(8);
      expect(card.querySelectorAll("details .family-row")).toHaveLength(2);
    });

    it("credits the datasets the model and the examples come from, under the results", async () => {
      await showResults();
      const footer = document.querySelector("footer");
      expect(footer.textContent).toContain("HC3");
      expect(footer.textContent).toContain("CC BY-SA 4.0");
      expect(footer.textContent).toContain("Kaggle");
      expect(within(footer).getByRole("link", { name: /HC3/ })).toHaveAttribute("href", "https://huggingface.co/datasets/Hello-SimpleAI/HC3");
      expect(footer.textContent).toContain("llm-generated-texts");
      expect(footer.textContent).toContain("no license stated"); // said openly, not hidden
    });

    it("offers the result as a PDF report", async () => {
      window.print = vi.fn();
      await showResults();
      await userEvent.click(screen.getByRole("button", { name: "Save report as PDF" }));
      expect(window.print).toHaveBeenCalledTimes(1);
    });

    it("says plainly when the text is not English, and opens the note that explains why", async () => {
      const foreign = {
        ...result,
        score: { ...result.score, verdict: "uncertain", verdict_label: "Can't tell" },
        warnings: [{ code: "not_english", message: "Only 4% of the words are ones the model knows. It learned from English text only." }],
      };
      await showResults(foreign, "Can't tell");
      const summary = document.getElementById("summary");
      expect(summary.textContent).toContain("does not look like English");
      expect(summary.textContent).not.toContain("The evidence points both ways"); // that would suggest the text was weighed
      expect(screen.getByText(/Things to know about this result/).closest("details")).toHaveAttribute("open");
    });

    it("opens the notes by itself when the passages disagree", async () => {
      await showResults({ ...result, warnings: [{ code: "mixed_text", message: "The passages disagree: 50% read as AI and 50% as human." }] });
      expect(screen.getByText(/Things to know about this result/).closest("details")).toHaveAttribute("open");
    });

    it("keeps warnings out of the way until asked", async () => {
      createAnalysis.mockResolvedValue(result);
      renderApp();
      typeText(TEXT);
      await userEvent.click(screen.getByRole("button", { name: "Analyze" }));
      const notes = (await screen.findByText(/Things to know about this result/, {}, { timeout: 4000 })).closest("details");
      expect(notes).not.toHaveAttribute("open");
    });

    it("explains an error on the processing screen and returns to the text with nothing lost", async () => {
      createAnalysis.mockRejectedValue(new ApiError({ status: 422, title: "Text too short", detail: "The text has 3 words; at least 20 are needed." }));
      renderApp();
      typeText("three little words");
      await userEvent.click(screen.getByRole("button", { name: "Analyze" }));

      expect(await screen.findByRole("heading", { name: "Text too short" })).toBeInTheDocument();
      expect(screen.getByText(/at least 20 are needed/)).toBeInTheDocument();
      await userEvent.click(screen.getByRole("button", { name: "Back to your text" }));
      expect(screen.getByLabelText("Text to analyze").value).toBe("three little words");
    });

    it("lets the user cancel while it is processing", async () => {
      createAnalysis.mockReturnValue(new Promise(() => {})); // never finishes
      renderApp();
      typeText(TEXT);
      await userEvent.click(screen.getByRole("button", { name: "Analyze" }));
      await userEvent.click(await screen.findByRole("button", { name: "Cancel" }));
      expect(screen.getByLabelText("Text to analyze").value).toBe(TEXT);
    });

    it("starts over from the results with a clean page", async () => {
      createAnalysis.mockResolvedValue(result);
      renderApp();
      typeText(TEXT);
      await userEvent.click(screen.getByRole("button", { name: "Analyze" }));
      await screen.findByRole("heading", { name: "Likely AI-generated" }, { timeout: 4000 });
      await userEvent.click(screen.getByRole("button", { name: "New analysis" }));
      expect(screen.getByLabelText("Text to analyze").value).toBe("");
    });
  });

  describe("uploading a PDF or Word file", () => {
    it("reads the file, then analyzes it, under one processing screen", async () => {
      createExtraction.mockResolvedValue({ text: TEXT, kind: "pdf", pages: 3, word_count: 21, character_count: TEXT.length });
      createAnalysis.mockResolvedValue(result);
      const { container } = renderApp();
      await userEvent.upload(fileInput(container), pdf("report.pdf"));

      expect(await screen.findByRole("heading", { name: "Likely AI-generated" }, { timeout: 4000 })).toBeInTheDocument();
      expect(createExtraction).toHaveBeenCalledWith(expect.objectContaining({ name: "report.pdf" }), expect.any(AbortSignal));
      expect(createAnalysis).toHaveBeenCalledWith(TEXT, null, expect.any(AbortSignal));
      expect(document.querySelectorAll("mark.passage")[0].textContent).toContain("First passage"); // highlights use the extracted text
    });

    it("shows the file-reading stage first", async () => {
      createExtraction.mockReturnValue(new Promise(() => {})); // still reading
      const { container } = renderApp();
      await userEvent.upload(fileInput(container), pdf("slow.pdf"));
      expect(await screen.findByRole("heading", { name: "Reading your file" })).toBeInTheDocument();
    });

    it("explains a file that cannot be read and does not analyze anything", async () => {
      createExtraction.mockRejectedValue(new ApiError({ status: 422, title: "Cannot read this document", detail: "No selectable text was found in this PDF. It looks like a scanned document." }));
      const { container } = renderApp();
      await userEvent.upload(fileInput(container), pdf("scan.pdf"));
      expect(await screen.findByText(/scanned document/)).toBeInTheDocument();
      expect(createAnalysis).not.toHaveBeenCalled();
      await userEvent.click(screen.getByRole("button", { name: "Back to your text" }));
      expect(screen.getByLabelText("Text to analyze").value).toBe("");
    });

    it("refuses an oversized file before uploading it, staying on the input screen", async () => {
      const { container } = renderApp();
      await userEvent.upload(fileInput(container), pdf("huge.pdf", 6_000_000));
      expect(await screen.findByRole("alert")).toHaveTextContent("larger than 5 MB");
      expect(createExtraction).not.toHaveBeenCalled();
      await waitFor(() => expect(screen.getByLabelText("Text to analyze")).toBeInTheDocument());
    });
  });
});
