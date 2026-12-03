/**
 * Screen 3: the answer first (verdict and highlighted text); every number behind it is one button away.
 *
 * SOLID: Single Responsibility. This file only arranges the parts; each part lives in results/ or method/.
 * MATERIAL: progressive disclosure keeps the first view calm; the detail opens on request.
 */
import { useEffect, useRef, useState } from "react";
import { useModel } from "../api/ModelContext.jsx";
import { evidenceHeadline } from "../lib/takeaways.js";
import HowItWorks from "../method/HowItWorks.jsx";
import EvidenceLedger from "../results/EvidenceLedger.jsx";
import HighlightedText from "../results/HighlightedText.jsx";
import MathDrawer from "../results/MathDrawer.jsx";
import Measurements from "../results/Measurements.jsx";
import Notes from "../results/Notes.jsx";
import PrintHeader from "../results/PrintHeader.jsx";
import VerdictCard from "../results/VerdictCard.jsx";
import WordEvidence from "../results/WordEvidence.jsx";

export default function ResultsScreen({ result, analyzedText }) {
  const { report } = useModel();
  const verdictRef = useRef(null);
  const [showMath, setShowMath] = useState(false);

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
        <Notes warnings={result.warnings} />
        <button type="button" className="btn-tonal math-toggle" aria-expanded={showMath} aria-controls="math" onClick={() => setShowMath((v) => !v)}>
          {showMath ? "Hide the math" : "Show the math behind this score"}
          <span className="chevron" aria-hidden="true" />
        </button>
        {/* Stays in the page while folded, so "Save report as PDF" still prints it. */}
        <div id="math" className="math" hidden={!showMath}>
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
        </div>
      </section>
      {showMath ? <HowItWorks /> : null}
    </>
  );
}
