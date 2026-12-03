/** STATS: the distribution of one measurement in each group (a smoothed histogram) with your text marked on it. */
import { binCenters, linearScale, niceTicks, smooth3 } from "../lib/chartMath.js";

// Drawn at about the size it is shown (cards are roughly 260 px wide), so the text stays readable instead of being scaled down.
const W = 260;
const H = 132;
const PAD = { l: 6, r: 6, t: 18, b: 22 };

/**
 * Two overlapping density curves (human texts in blue, AI texts dashed in purple) from the training data,
 * with the analysed text marked. The farther the marker sits from one curve's peak, the less typical it is of that group.
 */
export default function FeatureDistribution({ label, histogram, value, humanMean, aiMean }) {
  const { edges } = histogram;
  const lo = edges[0];
  const hi = edges[edges.length - 1];
  const centers = binCenters(edges);
  const human = smooth3(histogram.human);
  const ai = smooth3(histogram.ai);

  const x = linearScale([lo, hi], [PAD.l, W - PAD.r]);
  const base = H - PAD.b;
  const y = linearScale([0, Math.max(...human, ...ai) * 1.1], [base, PAD.t]);

  const line = (density) => centers.map((c, i) => `${i === 0 ? "M" : "L"} ${x(c).toFixed(1)} ${y(density[i]).toFixed(1)}`).join(" ");
  const area = (density) => `${line(density)} L ${x(centers[centers.length - 1]).toFixed(1)} ${base} L ${x(centers[0]).toFixed(1)} ${base} Z`;

  const hasMarker = value !== undefined;
  const outside = hasMarker && (value < lo || value > hi);
  const markerX = hasMarker ? x(Math.min(hi, Math.max(lo, value))) : 0;
  const anchor = markerX > W - 40 ? "end" : markerX < 40 ? "start" : "middle";
  const summary =
    `${label}. Human texts centre near ${humanMean.toFixed(1)} and AI texts near ${aiMean.toFixed(1)}.` +
    (hasMarker ? ` This text: ${value.toFixed(1)}${outside ? ", outside the range of most training texts" : ""}.` : "");

  return (
    <svg className="dist" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={summary}>
      <path d={area(human)} className="dist-area dist-area-human" />
      <path d={area(ai)} className="dist-area dist-area-ai" />
      <path d={line(human)} className="dist-line dist-line-human" />
      <path d={line(ai)} className="dist-line dist-line-ai" />
      <line x1={PAD.l} x2={W - PAD.r} y1={base} y2={base} className="dist-axis" />
      {niceTicks(lo, hi, 4).filter((t) => t >= lo && t <= hi).map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={base} y2={base + 4} className="dist-axis" />
          <text x={x(t)} y={H - 6} textAnchor="middle" className="dist-tick">{Number.isInteger(t) ? t : t.toFixed(1)}</text>
        </g>
      ))}
      {hasMarker ? (
        <>
          <line x1={markerX} x2={markerX} y1={PAD.t - 4} y2={base} className="dist-marker" />
          <text x={markerX} y={11} textAnchor={anchor} className="dist-marker-label">
            {value.toFixed(value < 10 ? 2 : 1)}{outside ? " ›" : ""}
          </text>
        </>
      ) : null}
    </svg>
  );
}
