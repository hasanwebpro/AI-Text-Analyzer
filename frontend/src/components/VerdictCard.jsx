import { forwardRef } from "react";
import { formatScore, formatSigned } from "../lib/format.js";
import Gauge from "./Gauge.jsx";

const COPY = {
  likely_ai: { title: "Likely AI-generated", body: "The writing patterns in this text match AI-generated text more than they match human writing." },
  likely_human: { title: "Likely human-written", body: "The writing patterns in this text look more like human writing than AI-generated text." },
  uncertain: { title: "Can't tell", body: "The evidence points both ways, so this result is inconclusive. Don't read anything into it." },
};

// The model has studied English only; text it cannot read is never judged, so the card must not suggest it was weighed.
const NOT_ENGLISH = { title: "Can't tell", body: "This text does not look like English, which is all the model has studied, so it cannot judge it. Ignore the number." };

const pct = (x) => `${Math.round(x * 100)}%`;

/** Four diverging bars: how far each family of measurements moved the score, toward human (left) or AI (right). */
function FamilyBars({ families }) {
  const reach = Math.max(1, ...families.map((f) => Math.abs(f.evidence)));
  return (
    <div className="families">
      <h3 className="families-title">What moved the score</h3>
      <ul className="families-rows">
        {families.map((f) => {
          const side = f.evidence >= 0 ? "ai" : "human";
          const neutral = Math.abs(f.evidence) < 0.05; // rounds to nothing: say so instead of naming a side
          const width = (Math.abs(f.evidence) / reach) * 50;
          return (
            <li key={f.key} className="families-row">
              <span className="families-label">{f.label}</span>
              <span className="families-track" aria-hidden="true">
                <span className={`families-fill families-${side}`} style={side === "ai" ? { left: "50%", width: `${width}%` } : { right: "50%", width: `${width}%` }} />
              </span>
              <span className="families-value num">
                {formatSigned(f.evidence, 1)}
                <span className="visually-hidden"> log-odds, {neutral ? "no push" : `toward ${side === "ai" ? "AI" : "human"}`}</span>
              </span>
            </li>
          );
        })}
      </ul>
      <p className="families-ends" aria-hidden="true"><span>toward human</span><span>toward AI</span></p>
    </div>
  );
}

const VerdictCard = forwardRef(function VerdictCard({ result }, ref) {
  const { score, reliability, passages, word_count: words, explanation } = result;
  const foreign = result.warnings.some((w) => w.code === "not_english");
  const copy = foreign ? NOT_ENGLISH : COPY[score.verdict];
  const tested = reliability.text_level;
  const range = score.interval
    ? `Most likely between ${formatScore(score.interval.low)} and ${formatScore(score.interval.high)}`
    : "Too short for a confidence range";

  return (
    <section id="summary" className="card verdict" aria-labelledby="verdict-title">
      <Gauge probability={score.probability_ai} />
      <div className="verdict-text">
        <h2 id="verdict-title" ref={ref} tabIndex={-1}>{copy.title}</h2>
        <p>{copy.body}</p>
        <ul className="verdict-facts">
          <li>{range}</li>
          <li>{words.toLocaleString()} words in {passages.length} {passages.length === 1 ? "passage" : "passages"}</li>
        </ul>
        {explanation.families?.length ? <FamilyBars families={explanation.families} /> : null}
        <p className="verdict-reliability">
          On {tested.n.toLocaleString()} texts it had never seen, this tool was right <strong>{pct(tested.accuracy)}</strong> of the time: it caught{" "}
          {pct(tested.recall)} of the AI texts and wrongly flagged {pct(1 - tested.specificity)} of the human ones. It is less reliable on writing unlike what it studied.{" "}
          <a href="#accuracy">How this was measured</a>
        </p>
        <div className="verdict-actions">
          <button type="button" className="btn-secondary" onClick={() => window.print()}>
            <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true"><path d="M10 3v9m0 0l-3.5-3.5M10 12l3.5-3.5M4 14v1.5A1.5 1.5 0 0 0 5.5 17h9a1.5 1.5 0 0 0 1.5-1.5V14" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>
            Save report as PDF
          </button>
        </div>
      </div>
    </section>
  );
});

export default VerdictCard;
