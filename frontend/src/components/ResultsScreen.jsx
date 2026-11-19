import { useEffect, useRef } from "react";
import { useModel } from "../api/ModelContext.jsx";
import HowItWorks from "../sections/HowItWorks.jsx";
import Labs from "../sections/Labs.jsx";
import { formatNumber, formatSigned, oddsPhrase } from "../lib/format.js";
import { evidenceHeadline, topContributions } from "../lib/takeaways.js";
import EvidenceLedger from "./EvidenceLedger.jsx";
import FeatureDistribution from "./FeatureDistribution.jsx";
import HighlightedText from "./HighlightedText.jsx";
import MathDrawer from "./MathDrawer.jsx";
import { Disclosure, GroupKey } from "./ui.jsx";
import VerdictCard from "./VerdictCard.jsx";
import WordEvidence from "./WordEvidence.jsx";

const CHARTS_SHOWN = 6;
const OPEN_NOTES = new Set(["mixed_text", "not_english"]); // warnings the reader must see without asking

function Measurements({ result, report }) {
  const byName = Object.fromEntries((report.features ?? []).map((f) => [f.name, f]));
  const contributions = result.explanation.contributions;
  const strongest = topContributions(contributions, CHARTS_SHOWN);
  const byFeature = Object.fromEntries(contributions.map((c) => [c.feature, c]));
  const families = report.feature_families ?? [{ key: "all", label: "All measurements", features: contributions.map((c) => c.feature) }];

  return (
    <section id="measurements" className="card" aria-labelledby="measure-title">
      <div className="card-head">
        <div>
          <h3 id="measure-title">Where this text sits</h3>
          <p className="muted">
            The {strongest.length} measurements that moved the score most. The line marks this text; the curves show how human and AI passages are spread.
          </p>
        </div>
        <div className="legend">
          <GroupKey group="human" />
          <GroupKey group="ai" />
        </div>
      </div>
      <ul className="feature-grid">
        {strongest.map((c) => (
          <li key={c.feature} className="feature-card">
            <div className="feature-head">
              <h4>{byName[c.feature]?.label ?? c.feature}</h4>
              <span className={`push push-${c.direction}`}>
                {c.direction === "neutral" ? "No push" : `${oddsPhrase(c.evidence)} toward ${c.direction === "ai" ? "AI" : "human"}`}
              </span>
            </div>
            <p className="feature-value num">
              {formatNumber(c.value, 2)} <span className="muted">{byName[c.feature]?.unit}</span>
            </p>
            <FeatureDistribution label={byName[c.feature]?.label ?? c.feature} histogram={report.histograms[c.feature]} value={c.value} humanMean={c.human_mean} aiMean={c.ai_mean} />
          </li>
        ))}
      </ul>
      <Disclosure summary={`All ${contributions.length} measurements, by family`}>
        <div className="table-scroll">
          <table className="data compact">
            <thead>
              <tr>
                <th scope="col">Measurement</th>
                <th scope="col" className="r">This text</th>
                <th scope="col" className="r">Human average</th>
                <th scope="col" className="r">AI average</th>
                <th scope="col" className="r">Evidence</th>
              </tr>
            </thead>
            {families.map((family) => (
              <tbody key={family.key}>
                <tr className="family-row"><th scope="rowgroup" colSpan={5}>{family.label}</th></tr>
                {family.features.filter((name) => byFeature[name]).map((name) => {
                  const c = byFeature[name];
                  return (
                    <tr key={name}>
                      <th scope="row">{byName[name]?.label ?? name} <span className="block muted">{byName[name]?.unit}</span></th>
                      <td className="r num">{formatNumber(c.value, 2)}</td>
                      <td className="r num">{formatNumber(c.human_mean, 2)}</td>
                      <td className="r num">{formatNumber(c.ai_mean, 2)}</td>
                      <td className={`r num evidence-${c.direction}`}>{formatSigned(c.evidence, 2)}</td>
                    </tr>
                  );
                })}
              </tbody>
            ))}
          </table>
        </div>
        <p className="muted">Evidence is in log-odds: positive pushes toward AI, negative toward human.</p>
      </Disclosure>
    </section>
  );
}

function Notes({ warnings }) {
  if (!warnings.length) return null;
  return (
    <details className="card notes" open={warnings.some((w) => OPEN_NOTES.has(w.code))}>
      <summary>
        Things to know about this result <span className="count">{warnings.length}</span>
      </summary>
      <ul>
        {warnings.map((w) => (
          <li key={w.code}>{w.message}</li>
        ))}
      </ul>
    </details>
  );
}

/** Shown only on paper: what was analysed, when, and with which model. */
function PrintHeader({ result }) {
  const trained = result.model.trained_at ? new Date(result.model.trained_at).toLocaleDateString() : "unknown date";
  return (
    <header className="print-only print-header">
      <h1>AI Text Analyzer report</h1>
      <p>
        Analysed on {new Date().toLocaleString()}. Model trained on {result.model.train_rows.toLocaleString()} texts ({result.model.source_name}) on {trained}.
      </p>
    </header>
  );
}

/** Screen 3: everything about the result on one page: the prediction, the highlighted text, the evidence and the accuracy. */
export default function ResultsScreen({ result, analyzedText }) {
  const { report } = useModel();
  const verdictRef = useRef(null);

  useEffect(() => {
    window.scrollTo({ top: 0 });
    verdictRef.current?.focus({ preventScroll: true });
  }, []);

  if (!report) return null;
  const labelOf = Object.fromEntries(result.narrative.map((n) => [n.feature, n.label]));
  return (
    <>
      <section className="results" aria-label="Analysis result">
        <PrintHeader result={result} />
        <VerdictCard ref={verdictRef} result={result} />
        <HighlightedText text={analyzedText} passages={result.passages} features={report.features ?? []} contributions={result.explanation.contributions} />
        <section id="evidence" className="card" aria-labelledby="ledger-title">
          <div className="card-head">
            <div>
              <h3 id="ledger-title">Why this score</h3>
              <p className="takeaway takeaway-sm">{evidenceHeadline(result.explanation.contributions, labelOf)}</p>
            </div>
          </div>
          <EvidenceLedger result={result} features={report.features ?? []} />
          <MathDrawer result={result} />
        </section>
        <WordEvidence words={result.words} tableSize={report.word_table?.rows.length} />
        <Measurements result={result} report={report} />
        <Notes warnings={result.warnings} />
        <p className="disclaimer">{result.disclaimer}</p>
      </section>
      <HowItWorks />
      <Labs />
    </>
  );
}
