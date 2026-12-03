/** Chapter 4 of "How it works". STATS: Welch's t-test, Cohen's d, Holm correction, effects by kind of writing. */

import { BarRows, EffectGrid } from "../../charts/EvaluationViews.jsx";
import { Disclosure } from "../../components/ui.jsx";
import { formatNumber, formatPValue, formatPercent, formatSigned } from "../../lib/format.js";
import { sourceLabel } from "../../lib/sources.js";
import { effectConsistency, effectCounts, familyWiseError } from "../../lib/takeaways.js";
import Chapter from "../Chapter.jsx";
import { byEffect, labelsOf } from "../helpers.js";

export default function TestChapter({ report }) {
  const labels = labelsOf(report.features);
  const rows = byEffect(report).map((f) => ({ f, t: report.hypothesis_tests[f.name] }));
  const counts = effectCounts(report);
  const consistency = effectConsistency(report.effects_by_source);
  const kinds = Object.keys(report.split.by_source ?? {});
  const span = Math.max(1.5, Math.ceil(Math.max(...rows.map((r) => Math.abs(r.t.cohens_d))) * 2) / 2);
  return (
    <Chapter
      id="test" number={4} title="Do the groups really differ?"
      takeaway={`${counts.meaningful} of ${counts.total} measurements differ by enough to matter. ${counts.significant === counts.total ? `All ${counts.total}` : `${counts.significant} of ${counts.total}`} are statistically significant, but with thousands of passages significance alone is easy to earn.`}
      why="Welch's t-test asks: if human and AI passages truly had the same average, how surprising would a gap this big be? Cohen's d shows how big the gap is, in standard deviations."
    >
      <BarRows
        rows={rows.map(({ f, t }) => ({ label: labels[f.name], value: t.cohens_d, note: `${t.effect_label} effect` }))}
        min={-span} max={span} baseline={0} format={(v) => formatSigned(v)}
      />
      <p className="muted bars-caption">Cohen's d: right of the line means humans score higher, left means AI scores higher. About 0.2 is small, 0.5 medium, 0.8 large.</p>
      <ul className="points">
        <li><strong>Holm correction.</strong> {counts.total} tests at 5% give about a {formatPercent(familyWiseError(counts.total))} chance of at least one false alarm, so every p-value is adjusted for the number of tests.</li>
        <li><strong>A rank test as a second opinion.</strong> The Mann-Whitney test compares ranks, so it does not assume a bell curve and a few extreme passages cannot sway it.</li>
      </ul>
      {consistency.total && kinds.length > 1 ? (
        <>
          <h4 className="sub">Does a gap point the same way in every kind of writing?</h4>
          <p className="chapter-why">
            Only {consistency.consistent} of {consistency.total} do. The others flip: a value that suggests AI in one kind of writing suggests a person in another.
            A single average hides that, which is why the overall gaps above look small and why a simple model struggles (chapter 6).
          </p>
          <EffectGrid
            kinds={kinds} kindLabel={sourceLabel}
            rows={consistency.rows.map((r) => ({ label: labels[r.name], byKind: r.byKind, consistent: r.consistent }))}
          />
          <p className="muted">Each cell is Cohen's d inside one kind of writing. Blue: humans score higher. Purple: AI scores higher.</p>
        </>
      ) : null}
      <Disclosure summary="Show the full test table">
        <div className="table-scroll">
          <table className="data compact">
            <thead>
              <tr><th scope="col">Measurement</th><th scope="col" className="r">Human − AI</th><th scope="col" className="r">95% interval</th><th scope="col" className="r">t</th><th scope="col" className="r">d</th><th scope="col" className="r">p (Holm)</th><th scope="col" className="r">p (rank test)</th></tr>
            </thead>
            <tbody>
              {rows.map(({ f, t }) => (
                <tr key={f.name}>
                  <th scope="row">{labels[f.name]}</th>
                  <td className="r num">{formatSigned(t.mean_difference)}</td>
                  <td className="r num">{formatNumber(t.ci_low)} to {formatNumber(t.ci_high)}</td>
                  <td className="r num">{formatSigned(t.t_statistic, 1)}</td>
                  <td className="r num">{formatSigned(t.cohens_d)}</td>
                  <td className="r num">{formatPValue(t.p_holm)}</td>
                  <td className="r num">{formatPValue(t.mann_whitney_p)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mono math-line">t = (M₁ − M₂) / √(s₁²/n₁ + s₂²/n₂)</p>
      </Disclosure>
    </Chapter>
  );
}
