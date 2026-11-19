import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  bestModel,
  effectConsistency,
  effectCounts,
  evidenceHeadline,
  familyWiseError,
  generalisationGap,
  largestEffect,
  largestLengthGap,
  mostImportant,
  passageReasons,
  strongestCorrelation,
  topContributions,
} from "./takeaways.js";

// The real trained model: the takeaways must hold for the numbers the app actually shows.
const report = JSON.parse(readFileSync(resolve(process.cwd(), "../backend/models/model.json"), "utf-8"));

describe("largestEffect", () => {
  it("finds the measurement that separates the groups most in the real model", () => {
    const top = largestEffect(report);
    expect(Object.keys(report.hypothesis_tests)).toContain(top.name);
    for (const t of Object.values(report.hypothesis_tests)) expect(Math.abs(top.d)).toBeGreaterThanOrEqual(Math.abs(t.cohens_d));
    expect(top.human).toBe(report.descriptive[top.name].human.mean);
  });

  it("works from the effect sizes alone", () => {
    const fake = {
      hypothesis_tests: { a: { cohens_d: 0.2 }, b: { cohens_d: -0.9 }, c: { cohens_d: 0.5 } },
      descriptive: { a: { human: { mean: 1 }, ai: { mean: 2 } }, b: { human: { mean: 3 }, ai: { mean: 4 } }, c: { human: { mean: 5 }, ai: { mean: 6 } } },
    };
    expect(largestEffect(fake)).toEqual({ name: "b", d: -0.9, human: 3, ai: 4 });
  });
});

describe("effectCounts", () => {
  it("counts significant, and separately meaningful, effects in the real model", () => {
    const c = effectCounts(report);
    expect(c.total).toBe(report.features?.length ?? Object.keys(report.hypothesis_tests).length);
    expect(c.significant).toBeGreaterThanOrEqual(c.meaningful);
    expect(c.meaningful).toBeGreaterThanOrEqual(1);
  });

  it("treats only medium and large effects as meaningful", () => {
    const fake = { hypothesis_tests: { a: { effect_label: "negligible", significant_holm: true }, b: { effect_label: "small", significant_holm: true }, c: { effect_label: "large", significant_holm: true } } };
    expect(effectCounts(fake)).toEqual({ total: 3, significant: 3, meaningful: 1 });
  });
});

describe("effectConsistency", () => {
  const effects = { steady: { a: 0.6, b: 0.9, c: 0.05 }, flips: { a: 0.7, b: -0.4 }, flat: { a: 0.02, b: -0.03 } };

  it("flags measurements whose gap changes sign between kinds of writing", () => {
    const result = effectConsistency(effects);
    expect(result.rows.map((r) => [r.name, r.consistent])).toEqual([["steady", true], ["flips", false], ["flat", false]]);
    expect(result.consistent).toBe(1);
    expect(result.total).toBe(3);
  });

  it("is empty for a model that learned from one kind of writing", () => {
    expect(effectConsistency({})).toEqual({ rows: [], consistent: 0, total: 0 });
    expect(effectConsistency(undefined).total).toBe(0);
  });
});

describe("largestLengthGap", () => {
  const stats = (human, ai) => ({ human: { mean: human }, ai: { mean: ai } });

  it("finds the kind of writing where human and AI texts differ most in length, in either direction", () => {
    const lc = {
      text_word_count: stats(183, 143),
      text_word_count_by_source: { abstracts: stats(284, 47), finance: stats(184, 212), medicine: stats(87, 192) },
    };
    expect(largestLengthGap(lc)).toEqual({ name: "abstracts", human: 284, ai: 47 }); // ratio 6.0, ahead of medicine's 2.2
    lc.text_word_count_by_source = { finance: stats(184, 212), medicine: stats(87, 192) };
    expect(largestLengthGap(lc).name).toBe("medicine"); // an AI text that is longer counts just the same
  });

  it("falls back to the overall figures when the model has one kind of writing", () => {
    expect(largestLengthGap({ text_word_count: stats(285, 47) })).toEqual({ name: null, human: 285, ai: 47 });
    expect(largestLengthGap({ text_word_count: stats(285, 47), text_word_count_by_source: {} }).name).toBeNull();
  });
});

describe("familyWiseError", () => {
  it("is the chance of at least one false alarm across several tests", () => {
    expect(familyWiseError(1)).toBeCloseTo(0.05);
    expect(familyWiseError(6)).toBeCloseTo(0.2649, 4);
    expect(familyWiseError(15)).toBeCloseTo(0.5367, 4);
  });
});

describe("strongestCorrelation", () => {
  it("returns the largest off-diagonal correlation in either group", () => {
    const s = strongestCorrelation(report.independence_check);
    expect(Math.abs(s.r)).toBeGreaterThan(0.3);
    expect(s.a).not.toBe(s.b);
    expect(["human", "ai"]).toContain(s.group);
  });

  it("ignores the diagonal", () => {
    const check = { feature_names: ["x", "y"], human: [[1, 0.1], [0.1, 1]], ai: [[1, -0.6], [-0.6, 1]] };
    expect(strongestCorrelation(check)).toEqual({ group: "ai", a: "x", b: "y", r: -0.6 });
  });
});

describe("bestModel", () => {
  it("names the model with the highest cross-validated AUC", () => {
    expect(bestModel(report.model_comparison)).toBe("boosted");
    expect(bestModel({ cv_folds: 5, naive_bayes: { cv_auc: 0.9 }, qda: { cv_auc: 0.8 }, boosted: { cv_auc: 0.85 } })).toBe("naive_bayes");
  });
});

describe("mostImportant", () => {
  it("ranks measurements by how far the AUC falls when they are scrambled", () => {
    const importance = { rows: [{ feature: "a", auc_drop: 0.01 }, { feature: "b", auc_drop: 0.08 }, { feature: "c", auc_drop: -0.002 }] };
    expect(mostImportant(importance, 2).map((r) => r.feature)).toEqual(["b", "a"]);
    expect(mostImportant(importance).length).toBe(3);
  });
});

describe("generalisationGap", () => {
  const evaluation = {
    by_source: { a: { balanced_accuracy: 0.9 }, b: { balanced_accuracy: 0.8 }, c: { balanced_accuracy: 0.7 } },
    unseen_source: { a: { balanced_accuracy: 0.8 }, b: { balanced_accuracy: 0.5 } },
  };

  it("compares the same kinds of writing when studied and when never studied", () => {
    const gap = generalisationGap(evaluation);
    expect(gap.seen).toBeCloseTo(0.85); // only the kinds that have both numbers
    expect(gap.unseen).toBeCloseTo(0.65);
    expect(gap.worst).toEqual({ name: "b", value: 0.5 });
    expect(gap.rows.map((r) => r.name)).toEqual(["a", "b"]);
  });

  it("is null when the model learned from a single kind of writing", () => {
    expect(generalisationGap({ by_source: {}, unseen_source: {} })).toBeNull();
  });
});

describe("topContributions", () => {
  it("keeps the strongest evidence in either direction", () => {
    const c = [{ feature: "a", evidence: 0.1 }, { feature: "b", evidence: -2 }, { feature: "c", evidence: 0.7 }];
    expect(topContributions(c, 2).map((x) => x.feature)).toEqual(["b", "c"]);
  });
});

describe("passageReasons", () => {
  const passage = { evidence: { a: 0.3, b: -1.1, c: 0.01, d: 0.6 }, features: { a: 12, b: 3.5, c: 0, d: 1 } };
  const labelOf = { a: "Sentence length", b: "Contractions", c: "Commas", d: "Word evidence" };

  it("names the measurements that moved one passage most, with its own values", () => {
    expect(passageReasons(passage, labelOf, 2)).toEqual([
      { feature: "b", label: "Contractions", evidence: -1.1, direction: "human", value: 3.5 },
      { feature: "d", label: "Word evidence", evidence: 0.6, direction: "ai", value: 1 },
    ]);
  });

  it("leaves out measurements that gave almost no evidence", () => {
    expect(passageReasons(passage, labelOf, 10).map((r) => r.feature)).toEqual(["b", "d", "a"]);
  });

  it("is empty for a passage that was not explained", () => {
    expect(passageReasons({ evidence: {}, features: {} }, labelOf)).toEqual([]);
  });
});

describe("evidenceHeadline", () => {
  const labelOf = { a: "Sentence length", b: "Word length", c: "Punctuation", d: "Word surprise", e: "Rhythm" };
  const c = (feature, evidence) => ({ feature, evidence, direction: evidence > 0.05 ? "ai" : evidence < -0.05 ? "human" : "neutral" });

  it("names what pushed toward AI and what pushed toward human, strongest first", () => {
    const text = evidenceHeadline([c("a", 1.2), c("b", -1.9), c("c", 0.5), c("d", 1.0)], labelOf);
    expect(text).toBe("Sentence length and word surprise pushed toward AI, while word length pushed toward human.");
  });

  it("copes with evidence that points one way only", () => {
    expect(evidenceHeadline([c("a", 1.2), c("b", 0.7)], labelOf)).toBe("Sentence length and word length pushed toward AI.");
    expect(evidenceHeadline([c("b", -1.4)], labelOf)).toBe("Word length pushed toward human.");
  });

  it("ignores measurements that gave almost no evidence", () => {
    expect(evidenceHeadline([c("a", 0.01), c("b", -0.02)], labelOf)).toBe("No single measurement pushed strongly either way.");
  });

  it("lists at most the two strongest on each side", () => {
    const text = evidenceHeadline([c("a", 3), c("b", 2), c("c", 1), c("d", 0.5)], labelOf);
    expect(text).toBe("Sentence length and word length pushed toward AI.");
  });
});
