/** The kinds of writing the model was trained and tested on, in words a reader understands. */
const LABELS = {
  "kaggle-abstracts": "Academic abstracts",
  "hc3-finance": "Finance questions",
  "hc3-medicine": "Medical questions",
  "hc3-open_qa": "General questions",
  "hc3-wiki_csai": "Computer-science wiki",
  "hc3-reddit_eli5": "Casual Reddit explanations",
  "llmgen-essay": "Student essays",
  "llmgen-reuters": "News articles",
  "llmgen-wp": "Short stories",
};

export const sourceLabel = (name) => LABELS[name] ?? name;

const pct = (x) => `${Math.round(x * 100)}%`;

/** Bar rows for the "does it work on every kind of writing?" chart: balanced accuracy, best first. */
export function sourceRows(bySource) {
  return Object.entries(bySource ?? {})
    .map(([name, s]) => ({ label: sourceLabel(name), value: s.balanced_accuracy, note: `${s.n.toLocaleString()} texts · AI caught ${pct(s.recall)} · humans cleared ${pct(s.specificity)}` }))
    .sort((a, b) => b.value - a.value);
}

export function weakestSource(bySource) {
  const entries = Object.entries(bySource ?? {});
  if (!entries.length) return null;
  const [name, s] = entries.reduce((worst, entry) => (entry[1].balanced_accuracy < worst[1].balanced_accuracy ? entry : worst));
  return { name, label: sourceLabel(name), value: s.balanced_accuracy };
}
