/** STATS: the evidence (Shapley values) behind one passage's own score. */

import { formatNumber, formatPercent, oddsPhrase } from "../lib/format.js";
import { passageReasons } from "../lib/takeaways.js";

const REASONS_SHOWN = 4;

/** Why one passage scored the way it did: its strongest evidence, with the passage's own values next to the group averages. */
export default function PassageInspector({ number, passage, features, averages }) {
  const labelOf = Object.fromEntries(features.map((f) => [f.name, f.label]));
  const unitOf = Object.fromEntries(features.map((f) => [f.name, f.unit]));
  const reasons = passageReasons(passage, labelOf, REASONS_SHOWN);
  return (
    <div className="inspector" role="region" aria-live="polite" aria-label={`Why passage ${number} scored ${formatPercent(passage.probability_ai)}`}>
      <div className="inspector-head">
        <h4>Passage {number}</h4>
        <span className="inspector-score num" style={{ "--p": passage.probability_ai }}>{formatPercent(passage.probability_ai)} chance of AI</span>
        <span className="muted">{passage.word_count} words</span>
      </div>
      {reasons.length ? (
        <ul className="inspector-reasons">
          {reasons.map((r) => (
            <li key={r.feature}>
              <span className="inspector-name">{r.label}</span>
              <span className="inspector-value num">
                {formatNumber(r.value, 2)} <span className="muted">{unitOf[r.feature]}</span>
              </span>
              <span className="inspector-typical muted num">
                human {formatNumber(averages[r.feature]?.human, 2)}, AI {formatNumber(averages[r.feature]?.ai, 2)}
              </span>
              <span className={`push push-${r.direction}`}>{oddsPhrase(r.evidence)} toward {r.direction === "ai" ? "AI" : "human"}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted">No measurement moved this passage far from a typical one.</p>
      )}
    </div>
  );
}
