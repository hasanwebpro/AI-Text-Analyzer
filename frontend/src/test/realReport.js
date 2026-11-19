import { readFileSync } from "node:fs";
import { resolve } from "node:path";

const RATE_BASE = 10_000;

/**
 * The public report the server builds from the real trained model (see ModelStore.report), rebuilt here so component tests
 * render the numbers the app will actually show. Labels are synthetic; everything numeric comes from models/model.json.
 */
export function realReport() {
  const artifact = JSON.parse(readFileSync(resolve(process.cwd(), "../backend/models/model.json"), "utf-8"));
  const names = Object.keys(artifact.descriptive);
  const words = artifact.word_evidence;
  const slots = words.vocabulary.length + 1;
  const rows = words.vocabulary
    .map((word, i) => ({
      word,
      human_per_10k: (words.human_counts[i] / words.human_total) * RATE_BASE,
      ai_per_10k: (words.ai_counts[i] / words.ai_total) * RATE_BASE,
      evidence: Math.log((words.ai_counts[i] + 1) / (words.ai_total + slots)) - Math.log((words.human_counts[i] + 1) / (words.human_total + slots)),
    }))
    .sort((a, b) => b.evidence - a.evidence);
  const half = Math.ceil(names.length / 2);
  const report = { ...artifact };
  for (const internal of ["word_model", "word_evidence", "reference_samples"]) delete report[internal];
  return {
    ...report,
    features: names.map((name) => ({ name, label: `Label ${name}`, unit: "units", formula: `formula for ${name}`, idea: `How ${name} differs.`, family: names.indexOf(name) < half ? "one" : "two" })),
    feature_families: [
      { key: "one", label: "Family one", features: names.slice(0, half) },
      { key: "two", label: "Family two", features: names.slice(half) },
    ],
    word_table: {
      rows,
      other_evidence: words.other_evidence,
      human_total: words.human_total,
      ai_total: words.ai_total,
      min_share: words.min_share,
      kinds_of_writing: words.kinds_of_writing,
    },
  };
}
