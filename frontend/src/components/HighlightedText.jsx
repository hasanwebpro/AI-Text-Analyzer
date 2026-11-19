import { useState } from "react";
import { formatNumber, formatPercent, formatScore, oddsPhrase } from "../lib/format.js";
import { buildSegments } from "../lib/segments.js";
import { passageReasons } from "../lib/takeaways.js";

const REASONS_SHOWN = 4;

/** Why one passage scored the way it did: its strongest evidence, with the passage's own values next to the group averages. */
function PassageInspector({ number, passage, features, averages }) {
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

/**
 * The user's own text, coloured passage by passage from human-like (blue) to AI-like (purple). The percentage tag next to
 * each passage means the colour is never the only signal. Selecting a passage shows the evidence behind its own score.
 */
export default function HighlightedText({ text, passages, features = [], contributions = [] }) {
  const segments = buildSegments(text, passages);
  const several = passages.length > 1;
  const canInspect = several && passages.some((p) => Object.keys(p.evidence ?? {}).length > 0);
  const [selected, setSelected] = useState(null);
  const averages = Object.fromEntries(contributions.map((c) => [c.feature, { human: c.human_mean, ai: c.ai_mean }]));
  const toggle = (index) => setSelected((current) => (current === index ? null : index));

  return (
    <section id="highlights" className="card" aria-labelledby="highlight-title">
      <div className="card-head">
        <div>
          <h3 id="highlight-title">Where it looks AI</h3>
          <p className="muted">
            {several
              ? `Each stretch below was scored on its own. The tag is its chance of being AI.${canInspect ? " Select a stretch to see why." : ""}`
              : "This text is short enough to be a single passage, so it is scored as one piece."}
          </p>
        </div>
        <div className="spectrum" aria-hidden="true">
          <span>Human-like</span>
          <span className="spectrum-bar" />
          <span>AI-like</span>
        </div>
      </div>
      <p className="highlight">
        {segments.map((s, i) => {
          if (s.probability === null) return <span key={i}>{s.text}</span>;
          const label = `Passage ${s.index}: ${formatScore(s.probability)} chance of AI`;
          const interactive = canInspect
            ? {
                role: "button",
                tabIndex: 0,
                "aria-pressed": selected === s.index,
                "aria-label": `${label}. Show why.`,
                onClick: () => toggle(s.index),
                onKeyDown: (event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    toggle(s.index);
                  }
                },
              }
            : { title: label };
          return (
            <mark key={i} className={`passage${canInspect ? " passage-pick" : ""}${selected === s.index ? " passage-on" : ""}`} style={{ "--p": s.probability }} {...interactive}>
              {several ? <sup className="passage-tag num">{formatScore(s.probability)}</sup> : null}
              {s.text}
            </mark>
          );
        })}
      </p>
      {canInspect && selected !== null ? (
        <PassageInspector number={selected} passage={passages[selected - 1]} features={features} averages={averages} />
      ) : null}
    </section>
  );
}
