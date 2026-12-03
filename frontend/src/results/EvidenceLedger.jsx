import { useState } from "react";
import { ledgerSteps, linearScale, niceTicks } from "../lib/chartMath.js";
import { formatNumber, formatPercent, formatSigned, oddsPhrase } from "../lib/format.js";
import { Disclosure } from "../components/ui.jsx";

const STRONGEST_SHOWN = 6;

function describeStep(step, result, unitOf) {
  if (step.kind === "start") return "what the model says before looking at this text";
  if (step.kind === "total") return `${formatPercent(result.score.raw_probability_ai)} before calibration`;
  if (step.kind === "rest") return "each moved the score only a little";
  return `this text: ${formatNumber(result.features[step.feature], 2)} ${unitOf[step.feature] ?? ""}`;
}

/**
 * The signature view: the score is built like a bank balance. It starts at the model's score for a typical passage, then
 * each measurement adds or removes evidence. All amounts are log-odds, so they simply add up to the total.
 *
 * STATS: additive log-odds. Typical-passage score + one Shapley share per measurement = score before calibration.
 */
export default function EvidenceLedger({ result, features = [] }) {
  const { explanation, narrative } = result;
  const [showAll, setShowAll] = useState(false);
  const labelOf = Object.fromEntries(narrative.map((n) => [n.feature, n.label]));
  const unitOf = Object.fromEntries(features.map((f) => [f.name, f.unit]));
  const contributions = explanation.contributions.map((c) => ({ ...c, label: labelOf[c.feature] }));
  const steps = ledgerSteps(explanation.baseline_log_odds, contributions, showAll ? Infinity : STRONGEST_SHOWN);
  const canFold = contributions.length > STRONGEST_SHOWN;

  // The axis is laid out for every row, so it does not jump when the smaller measurements are unfolded.
  const edges = ledgerSteps(explanation.baseline_log_odds, contributions).flatMap((s) => [s.start, s.end]).concat(0);
  const ticks = niceTicks(Math.min(...edges), Math.max(...edges), 6);
  const position = linearScale([ticks[0], ticks[ticks.length - 1]], [0, 100]);

  return (
    <div className="ledger">
      <div className="ledger-axis" aria-hidden="true">
        <span className="ledger-axis-side">
          <span className="ledger-pole ledger-pole-human">← more human</span>
          <span className="ledger-pole ledger-pole-ai">more AI →</span>
        </span>
        <span className="ledger-axis-track">
          {ticks.map((t) => (
            <span key={t} className="ledger-tick num" style={{ left: `${position(t)}%` }}>{t}</span>
          ))}
        </span>
        <span />
      </div>
      <ol className="ledger-rows">
        {steps.map((step) => {
          const from = Math.min(step.start, step.end);
          const to = Math.max(step.start, step.end);
          const delta = step.end - step.start;
          const direction = step.kind === "evidence" || step.kind === "rest" ? step.direction : delta >= 0 ? "ai" : "human";
          return (
            <li key={step.kind === "evidence" ? step.feature : step.kind} className={`ledger-row ledger-${step.kind}`}>
              <div className="ledger-label">
                <strong>{step.label}</strong>
                <span className="muted">{describeStep(step, result, unitOf)}</span>
              </div>
              <div className="ledger-track">
                {ticks.map((t) => (
                  <span key={t} className={t === 0 ? "ledger-grid ledger-grid-zero" : "ledger-grid"} style={{ left: `${position(t)}%` }} />
                ))}
                <span
                  className={`ledger-bar ledger-bar-${direction}`}
                  style={{ left: `${position(from)}%`, width: `${Math.max(position(to) - position(from), 0.8)}%` }}
                />
              </div>
              <div className="ledger-value num">
                {step.kind === "total" ? formatSigned(step.end, 2) : formatSigned(delta, 2)}
                {step.kind === "evidence" || step.kind === "rest" ? <small>{direction === "neutral" ? "no push" : `${oddsPhrase(delta)} ${direction === "ai" ? "AI" : "human"}`}</small> : null}
                {step.kind === "start" ? <small>starting point</small> : null}
                {step.kind === "total" ? <small>log-odds</small> : null}
              </div>
            </li>
          );
        })}
      </ol>
      {canFold ? (
        <button type="button" className="link-btn ledger-toggle" aria-expanded={showAll} onClick={() => setShowAll((v) => !v)}>
          {showAll ? `Show only the strongest ${STRONGEST_SHOWN}` : `Show all ${contributions.length} measurements`}
        </button>
      ) : null}
      <div className="ledger-result">
        <span>{formatPercent(result.score.raw_probability_ai)} before calibration</span>
        <span className="ledger-arrow" aria-hidden="true">→</span>
        <strong className="num">{formatPercent(result.score.probability_ai)} after calibration</strong>
      </div>
      <p className="ledger-note muted">Zero means 50/50. Every +1 multiplies the odds of "AI" by about 2.7; every −1 divides them by 2.7.</p>
      <Disclosure summary="How to read this">
        <ul className="points">
          <li><strong>Starting point.</strong> The model's score for a passage whose every measurement is typical (the median). It is where every text begins.</li>
          <li><strong>Each bar.</strong> One measurement's share of the move away from the starting point. Right adds evidence for AI, left for human. The shares are Shapley values, so they always add up exactly to the total.</li>
          {explanation.n_passages > 1 ? <li><strong>Passages.</strong> The text was scored in {explanation.n_passages} passages and the evidence averaged, so a long text is not automatically more extreme.</li> : null}
          <li><strong>Calibration.</strong> The total is rescaled (×{formatNumber(explanation.calibration.slope, 2)}, {formatSigned(explanation.calibration.intercept, 2)}) so that a score of 80% means about 80% of such texts really were AI.</li>
        </ul>
      </Disclosure>
    </div>
  );
}
