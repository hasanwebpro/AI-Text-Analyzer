/** Plain facts the chapter headlines are built from, computed from the trained model so they can never drift from the numbers. */
import { evidenceDirection } from "./chartMath.js";

/** The measurement with the biggest gap between the groups (largest |Cohen's d|). */
export function largestEffect(report) {
  const [name, test] = Object.entries(report.hypothesis_tests).reduce((best, entry) => (Math.abs(entry[1].cohens_d) > Math.abs(best[1].cohens_d) ? entry : best));
  const { human, ai } = report.descriptive[name];
  return { name, d: test.cohens_d, human: human.mean, ai: ai.mean };
}

/** How many gaps are statistically significant after correction, and how many are also big enough to matter (medium or large). */
export function effectCounts(report) {
  const tests = Object.values(report.hypothesis_tests);
  return {
    total: tests.length,
    significant: tests.filter((t) => t.significant_holm).length,
    meaningful: tests.filter((t) => t.effect_label === "medium" || t.effect_label === "large").length,
  };
}

/**
 * Where human and AI texts differ most in length. A ratio is compared, so an AI text that is longer counts the same as one that is shorter.
 * Falls back to the overall means (name null) when the model learned from a single kind of writing.
 */
export function largestLengthGap(lengthConfound) {
  const rows = Object.entries(lengthConfound.text_word_count_by_source ?? {}).map(([name, g]) => ({ name, human: g.human.mean, ai: g.ai.mean }));
  if (!rows.length) return { name: null, human: lengthConfound.text_word_count.human.mean, ai: lengthConfound.text_word_count.ai.mean };
  const ratio = (r) => Math.max(r.human / r.ai, r.ai / r.human);
  return rows.reduce((best, r) => (ratio(r) > ratio(best) ? r : best));
}

/** Chance of at least one false alarm when `tests` independent tests are each run at level `alpha`. */
export function familyWiseError(tests, alpha = 0.05) {
  return 1 - (1 - alpha) ** tests;
}

/** The largest correlation between two different measurements, in either group. */
export function strongestCorrelation(check) {
  const names = check.feature_names;
  let best = { group: "human", a: names[0], b: names[1], r: 0 };
  for (const group of ["human", "ai"]) {
    names.forEach((a, i) =>
      names.forEach((b, j) => {
        if (j > i && Math.abs(check[group][i][j]) > Math.abs(best.r)) best = { group, a, b, r: check[group][i][j] };
      }),
    );
  }
  return best;
}

const NEGLIGIBLE_D = 0.1;

/**
 * Does each measurement point the same way in every kind of writing? `effects` maps measurement -> kind -> Cohen's d.
 * A row is consistent when every gap that is not negligible has the same sign.
 */
export function effectConsistency(effects) {
  const rows = Object.entries(effects ?? {}).map(([name, byKind]) => {
    const signs = Object.values(byKind).filter((d) => Math.abs(d) >= NEGLIGIBLE_D).map(Math.sign);
    return { name, byKind, consistent: signs.length > 0 && signs.every((s) => s === signs[0]) };
  });
  return { rows, consistent: rows.filter((r) => r.consistent).length, total: rows.length };
}

export const MODEL_KEYS = ["naive_bayes", "qda", "boosted"];

/** The model with the highest cross-validated AUC. */
export function bestModel(comparison) {
  return MODEL_KEYS.filter((key) => comparison[key]).reduce((best, key) => (comparison[key].cv_auc > comparison[best].cv_auc ? key : best));
}

/** Measurements ranked by how far the AUC falls when their values are scrambled. */
export function mostImportant(importance, limit = Infinity) {
  return [...importance.rows].sort((a, b) => b.auc_drop - a.auc_drop).slice(0, limit);
}

/**
 * The same held-out texts scored twice: by the model that studied their kind of writing, and by one that never did.
 * Only kinds with both numbers are compared. Null when there is nothing to compare.
 */
export function generalisationGap(evaluation) {
  const rows = Object.keys(evaluation.unseen_source ?? {})
    .filter((name) => evaluation.by_source?.[name])
    .map((name) => ({ name, seen: evaluation.by_source[name].balanced_accuracy, unseen: evaluation.unseen_source[name].balanced_accuracy }));
  if (!rows.length) return null;
  const mean = (key) => rows.reduce((sum, r) => sum + r[key], 0) / rows.length;
  const worst = rows.reduce((a, b) => (b.unseen < a.unseen ? b : a));
  return { rows, seen: mean("seen"), unseen: mean("unseen"), worst: { name: worst.name, value: worst.unseen } };
}

/** The contributions that moved the score most, in either direction. */
export function topContributions(contributions, limit) {
  return [...contributions].sort((a, b) => Math.abs(b.evidence) - Math.abs(a.evidence)).slice(0, limit);
}

/** Why one passage scored the way it did: its strongest pieces of evidence, with the passage's own values. */
export function passageReasons(passage, labelOf, limit = 3) {
  return Object.entries(passage.evidence ?? {})
    .map(([feature, evidence]) => ({ feature, label: labelOf[feature] ?? feature, evidence, direction: evidenceDirection(evidence), value: passage.features?.[feature] }))
    .filter((r) => r.direction !== "neutral")
    .sort((a, b) => Math.abs(b.evidence) - Math.abs(a.evidence))
    .slice(0, limit);
}

const upperFirst = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const joinNames = (names) => (names.length === 2 ? `${names[0]} and ${names[1]}` : names[0]);

/** One sentence on what moved this text's score: the (up to) two strongest pushes toward AI and toward human. */
export function evidenceHeadline(contributions, labelOf) {
  const names = (direction, order) =>
    contributions
      .filter((c) => c.direction === direction)
      .sort((a, b) => order * (b.evidence - a.evidence))
      .slice(0, 2)
      .map((c) => labelOf[c.feature].toLowerCase());
  const toward = { ai: names("ai", 1), human: names("human", -1) };
  if (!toward.ai.length && !toward.human.length) return "No single measurement pushed strongly either way.";
  if (toward.ai.length && toward.human.length) {
    return `${upperFirst(joinNames(toward.ai))} pushed toward AI, while ${joinNames(toward.human)} pushed toward human.`;
  }
  const side = toward.ai.length ? "ai" : "human";
  return `${upperFirst(joinNames(toward[side]))} pushed toward ${side === "ai" ? "AI" : "human"}.`;
}
