/** STATS: where the text sits on the measurements that moved its score most, against both groups' distributions. */

import FeatureDistribution from "../charts/FeatureDistribution.jsx";
import { Disclosure, GroupKey } from "../components/ui.jsx";
import { formatNumber, formatSigned, oddsPhrase } from "../lib/format.js";
import { topContributions } from "../lib/takeaways.js";

const CHARTS_SHOWN = 6;

export default function Measurements({ result, report }) {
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
