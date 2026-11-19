import { describe, expect, it } from "vitest";
import { sourceLabel, sourceRows, weakestSource } from "./sources.js";

const bySource = {
  "kaggle-abstracts": { n: 1000, accuracy: 0.9, recall: 0.9, specificity: 0.8, balanced_accuracy: 0.85, auc: 0.93 },
  "hc3-reddit_eli5": { n: 800, accuracy: 0.7, recall: 0.75, specificity: 0.65, balanced_accuracy: 0.7, auc: 0.78 },
  "hc3-finance": { n: 600, accuracy: 0.95, recall: 0.97, specificity: 0.93, balanced_accuracy: 0.95, auc: 0.99 },
};

describe("sourceLabel", () => {
  it("turns dataset ids into words a reader understands", () => {
    expect(sourceLabel("kaggle-abstracts")).toBe("Academic abstracts");
    expect(sourceLabel("hc3-reddit_eli5")).toBe("Casual Reddit explanations");
  });
  it("names the kinds of writing from the llm-generated-texts dataset", () => {
    expect(sourceLabel("llmgen-essay")).toBe("Student essays");
    expect(sourceLabel("llmgen-reuters")).toBe("News articles");
    expect(sourceLabel("llmgen-wp")).toBe("Short stories");
  });
  it("falls back to the id for a source it does not know", () => {
    expect(sourceLabel("my-corpus")).toBe("my-corpus");
  });
});

describe("sourceRows", () => {
  it("lists every kind of writing, best first, with what it means in a note", () => {
    const rows = sourceRows(bySource);
    expect(rows.map((r) => r.label)).toEqual(["Finance questions", "Academic abstracts", "Casual Reddit explanations"]);
    expect(rows[0].value).toBeCloseTo(0.95);
    expect(rows[2].note).toBe("800 texts · AI caught 75% · humans cleared 65%");
  });
  it("is empty when the model learned from one kind of writing only", () => {
    expect(sourceRows({})).toEqual([]);
  });
});

describe("weakestSource", () => {
  it("names the kind of writing with the lowest balanced accuracy", () => {
    expect(weakestSource(bySource)).toEqual({ name: "hc3-reddit_eli5", label: "Casual Reddit explanations", value: 0.7 });
  });
  it("returns null with nothing to compare", () => {
    expect(weakestSource({})).toBeNull();
  });
});
