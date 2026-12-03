import { useState } from "react";
import { formatScore } from "../lib/format.js";
import { buildSegments } from "../lib/segments.js";
import PassageInspector from "./PassageInspector.jsx";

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
    <section id="highlights" className="card highlights" aria-labelledby="highlight-title">
      <div className="card-head">
        <div>
          <h3 id="highlight-title">Where it looks AI</h3>
          <p className="muted">
            {several
              ? `Each passage shows its chance of being AI.${canInspect ? " Select one to see why." : ""}`
              : "This text is short enough to be a single passage, so it is scored as one piece."}
          </p>
        </div>
        <div className="spectrum" aria-hidden="true">
          <span>Human-like</span>
          <span className="spectrum-bar" />
          <span>AI-like</span>
        </div>
      </div>
      {/* MATERIAL: "supporting pane" layout. The text is the main pane; the passage list and the reasons sit beside it. */}
      <div className={several ? "highlights-layout has-pane" : "highlights-layout"}>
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
      {several ? (
        <div className="passage-pane">
          <ul className="passage-list" aria-label="Passages">
            {passages.map((p, i) => (
              <li key={i}>
                <button type="button" className={selected === i + 1 ? "passage-row passage-row-on" : "passage-row"} style={{ "--p": p.probability_ai }}
                  aria-pressed={selected === i + 1} disabled={!canInspect} onClick={() => toggle(i + 1)}>
                  <span>Passage {i + 1}</span>
                  <span className="passage-meter" aria-hidden="true"><span /></span>
                  <strong className="num">{formatScore(p.probability_ai)}</strong>
                </button>
              </li>
            ))}
          </ul>
          {canInspect && selected !== null ? (
            <PassageInspector number={selected} passage={passages[selected - 1]} features={features} averages={averages} />
          ) : null}
        </div>
      ) : null}
      </div>
    </section>
  );
}
