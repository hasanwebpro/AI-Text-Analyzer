import { logOddsToProbability } from "../lib/chartMath.js";
import { formatNumber, formatPercent, formatSigned } from "../lib/format.js";
import { topContributions } from "../lib/takeaways.js";
import { Disclosure } from "../components/ui.jsx";

/**
 * Every number behind the score, in the order a student would check it by hand.
 * STATS: baseline log-odds, plus the evidence, turned into a probability, then calibrated.
 */
export default function MathDrawer({ result }) {
  const { explanation: e, narrative, passages } = result;
  const labelOf = Object.fromEntries(narrative.map((n) => [n.feature, n.label]));
  const several = passages.length > 1;
  const raw = e.posterior_log_odds;
  const ranked = topContributions(e.contributions, e.contributions.length);
  const evidenceSum = e.contributions.reduce((sum, c) => sum + c.evidence, 0);

  return (
    <Disclosure summary="Show the arithmetic">
      <div className="drawer-body">
        <h4>1. Start from a typical passage</h4>
        <p>
          A passage whose every measurement sits at the median gets <span className="mono">{formatSigned(e.baseline_log_odds, 3)}</span> log-odds from the model,
          which is <span className="mono">{formatPercent(logOddsToProbability(e.baseline_log_odds))}</span> before calibration. Log-odds are{" "}
          <span className="mono">ln(p / (1 − p))</span>: 0 means 50/50.
        </p>

        <h4>2. Give each measurement its share of the difference</h4>
        <p>
          The measurements are switched from “typical” to this text's values one at a time, in many random orders. A measurement's evidence is the average
          change in the score at the moment it is switched on (its Shapley value){several ? `, averaged over the ${passages.length} passages` : ""}.
        </p>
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
            <tbody>
              {ranked.map((c) => (
                <tr key={c.feature}>
                  <th scope="row">{labelOf[c.feature]}</th>
                  <td className="r num">{formatNumber(c.value, 3)}</td>
                  <td className="r num">{formatNumber(c.human_mean, 3)}</td>
                  <td className="r num">{formatNumber(c.ai_mean, 3)}</td>
                  <td className="r num strong">{formatSigned(c.evidence, 3)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <h4>3. Add everything up</h4>
        <p className="mono math-line">
          {formatSigned(e.baseline_log_odds, 3)} {evidenceSum < 0 ? "−" : "+"} {Math.abs(evidenceSum).toFixed(3)} (all evidence) = {formatSigned(raw, 3)}
        </p>
        <p className="muted">The shares always add up exactly, because each order of switching is a path from the typical passage to this text.</p>

        <h4>4. Calibrate, then turn log-odds into a probability</h4>
        <p className="mono math-line">
          {formatNumber(e.calibration.slope, 3)} × ({formatNumber(raw, 3)}) {e.calibration.intercept < 0 ? "−" : "+"} {Math.abs(e.calibration.intercept).toFixed(3)} = {formatSigned(e.calibrated_log_odds, 3)}
        </p>
        <p className="mono math-line">
          P(AI | text) = 1 / (1 + e<sup>−({formatNumber(e.calibrated_log_odds, 3)})</sup>) = {formatNumber(logOddsToProbability(e.calibrated_log_odds), 4)}
        </p>

        {several ? (
          <>
            <h4>Passage by passage</h4>
            <div className="table-scroll">
              <table className="data compact">
                <thead>
                  <tr>
                    <th scope="col">Passage</th>
                    <th scope="col" className="r">Words</th>
                    <th scope="col" className="r">Log-odds</th>
                    <th scope="col" className="r">Chance of AI</th>
                  </tr>
                </thead>
                <tbody>
                  {passages.map((p, i) => (
                    <tr key={p.start}>
                      <th scope="row">{i + 1}</th>
                      <td className="r num">{p.word_count}</td>
                      <td className="r num">{formatSigned(p.log_odds, 2)}</td>
                      <td className="r num">{formatPercent(p.probability_ai)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="muted">
              The text's score is the mean of the passages' log-odds. The 95% range comes from the spread between passages: mean ± t × SD / √n
              (t from the t-distribution with n − 1 degrees of freedom).
            </p>
          </>
        ) : null}

        <h4>What if AI texts were rarer or commoner where you work?</h4>
        <table className="data prior-table">
          <thead>
            <tr>
              <th scope="col">If AI texts make up…</th>
              <th scope="col" className="r">…this text's chance of AI is</th>
            </tr>
          </thead>
          <tbody>
            {result.prior_sensitivity.map((row) => (
              <tr key={row.prior_ai}>
                <th scope="row">{Math.round(row.prior_ai * 100)}% of submissions</th>
                <td className="r num">{formatPercent(row.probability_ai)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">
          That is Bayes' theorem at work: the starting assumption is part of the answer. The model learned from data in which {formatPercent(e.prior_ai)} of texts were AI;
          a different base rate adds ln(odds) of the new rate minus ln(odds) of that one.
        </p>
      </div>
    </Disclosure>
  );
}
