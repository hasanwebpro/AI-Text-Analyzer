/** Chapter 3 of "How it works". STATS: descriptive statistics, histograms and box plots of human vs AI passages. */

import BoxPlot from "../../charts/BoxPlot.jsx";
import FeatureDistribution from "../../charts/FeatureDistribution.jsx";
import { Disclosure, GroupKey } from "../../components/ui.jsx";
import { formatNumber, formatSigned } from "../../lib/format.js";
import { largestEffect } from "../../lib/takeaways.js";
import Chapter from "../Chapter.jsx";
import { byEffect, labelsOf, meanDigits } from "../helpers.js";

const CLEAREST_SHOWN = 6;

export default function DescribeChapter({ report }) {
  const top = largestEffect(report);
  const labels = labelsOf(report.features);
  const ranked = byEffect(report);
  const clearest = ranked.slice(0, CLEAREST_SHOWN);
  return (
    <Chapter
      id="describe" number={3} title="Human and AI writing, side by side"
      takeaway={`${labels[top.name]} shows the clearest gap: human passages average ${formatNumber(top.human, meanDigits(top.human))}, AI passages ${formatNumber(top.ai, meanDigits(top.ai))}. Where two curves overlap, that measurement alone cannot tell the groups apart.`}
    >
      <div className="legend"><GroupKey group="human" /><GroupKey group="ai" /></div>
      <div className="describe-grid">
        {clearest.map((f) => {
          const d = report.descriptive[f.name];
          return (
            <article key={f.name} className="mini-card">
              <h4>{f.label}</h4>
              <FeatureDistribution label={f.label} histogram={report.histograms[f.name]} humanMean={d.human.mean} aiMean={d.ai.mean} />
              <p className="mini-means num"><span className="mean-human">Human {formatNumber(d.human.mean, meanDigits(d.human.mean))}</span><span className="mean-ai">AI {formatNumber(d.ai.mean, meanDigits(d.ai.mean))}</span></p>
            </article>
          );
        })}
      </div>
      <p className="muted bars-caption">The {clearest.length} measurements with the largest gaps, from one random passage per study text.</p>
      <Disclosure summary={`Box plots and summary table for all ${report.features.length}`}>
        <div className="box-grid">
          {ranked.map((f) => (
            <figure key={f.name}>
              <figcaption>{f.label}</figcaption>
              <BoxPlot label={f.label} stats={report.descriptive[f.name]} />
            </figure>
          ))}
        </div>
        <div className="table-scroll">
          <table className="data compact">
            <thead>
              <tr><th scope="col">Measurement</th><th scope="col" className="r">Human mean (SD)</th><th scope="col" className="r">AI mean (SD)</th><th scope="col" className="r">Human median</th><th scope="col" className="r">AI median</th><th scope="col" className="r">Skew (H / AI)</th></tr>
            </thead>
            <tbody>
              {report.features.map((f) => {
                const d = report.descriptive[f.name];
                return (
                  <tr key={f.name}>
                    <th scope="row">{f.label}</th>
                    <td className="r num">{formatNumber(d.human.mean)} ({formatNumber(d.human.std)})</td>
                    <td className="r num">{formatNumber(d.ai.mean)} ({formatNumber(d.ai.std)})</td>
                    <td className="r num">{formatNumber(d.human.median)}</td>
                    <td className="r num">{formatNumber(d.ai.median)}</td>
                    <td className="r num">{formatSigned(d.human.skewness, 1)} / {formatSigned(d.ai.skewness, 1)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="muted">Box = the middle half of passages, line = median, dot = mean, whiskers reach 1.5 × IQR. A skew far from 0 means a bell curve is only a rough description.</p>
      </Disclosure>
    </Chapter>
  );
}
