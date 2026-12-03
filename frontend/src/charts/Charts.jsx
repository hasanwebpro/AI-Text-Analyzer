/** STATS: histogram with a fitted curve, ROC curve and calibration (reliability) diagram, drawn by hand in SVG. */
import { binCenters, linearScale, niceTicks } from "../lib/chartMath.js";

const W = 360;
const H = 220;

/** Bars from histogram edges and counts, with an optional overlaid curve and vertical reference lines. */
export function Histogram({ edges, counts, curve, marks = [], label, xFormat = (v) => v }) {
  const pad = { l: 8, r: 8, t: 14, b: 26 };
  const x = linearScale([edges[0], edges[edges.length - 1]], [pad.l, W - pad.r]);
  const centers = binCenters(edges);
  const curveValues = curve ? centers.map(curve) : [];
  const top = Math.max(...counts, ...curveValues, 1) * 1.1;
  const y = linearScale([0, top], [H - pad.b, pad.t]);
  const ticks = niceTicks(edges[0], edges[edges.length - 1], 5).filter((t) => t >= edges[0] && t <= edges[edges.length - 1]);

  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={label}>
      {counts.map((c, i) => (
        <rect key={edges[i]} x={x(edges[i]) + 0.5} y={y(c)} width={Math.max(x(edges[i + 1]) - x(edges[i]) - 1, 0.5)} height={H - pad.b - y(c)} className="bar" rx="1.5" />
      ))}
      {curve ? (
        <path className="curve" d={centers.map((c, i) => `${i === 0 ? "M" : "L"} ${x(c).toFixed(1)} ${y(curveValues[i]).toFixed(1)}`).join(" ")} />
      ) : null}
      <line x1={pad.l} x2={W - pad.r} y1={H - pad.b} y2={H - pad.b} className="axis" />
      {ticks.map((t) => (
        <text key={t} x={x(t)} y={H - 8} textAnchor="middle" className="tick">{xFormat(t)}</text>
      ))}
      {marks.map((m) => (
        <g key={m.label}>
          <line x1={x(m.at)} x2={x(m.at)} y1={pad.t - 4} y2={H - pad.b} className="mark" />
          <text x={x(m.at) + 4} y={pad.t + 4} className="tick">{m.label}</text>
        </g>
      ))}
    </svg>
  );
}

const S = 260;
const M = 34;

/** ROC curves: how many AI texts are caught (up) for how many human texts are wrongly flagged (across). */
export function RocChart({ curves }) {
  const x = linearScale([0, 1], [M, S - 10]);
  const y = linearScale([0, 1], [S - M, 10]);
  return (
    <svg className="chart chart-square" viewBox={`0 0 ${S} ${S}`} role="img" aria-label={`ROC curves. ${curves.map((c) => `${c.label}: AUC ${c.auc.toFixed(3)}`).join(". ")}`}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <g key={t}>
          <line x1={M} x2={S - 10} y1={y(t)} y2={y(t)} className="grid" />
          <text x={M - 6} y={y(t) + 3} textAnchor="end" className="tick">{t}</text>
          <text x={x(t)} y={S - M + 14} textAnchor="middle" className="tick">{t}</text>
        </g>
      ))}
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="diagonal" />
      {curves.map((c) => (
        <path key={c.label} className={`roc ${c.className}`} d={c.fpr.map((f, i) => `${i === 0 ? "M" : "L"} ${x(f).toFixed(1)} ${y(c.tpr[i]).toFixed(1)}`).join(" ")} />
      ))}
      <text x={S / 2} y={S - 4} textAnchor="middle" className="tick">human texts wrongly flagged</text>
      <text x={10} y={S / 2} className="tick" transform={`rotate(-90 10 ${S / 2})`} textAnchor="middle">AI texts caught</text>
    </svg>
  );
}

/** Reliability diagram: when the model says X%, how often is the text really AI? Dots on the diagonal are well calibrated. */
export function CalibrationChart({ bins }) {
  const x = linearScale([0, 1], [M, S - 10]);
  const y = linearScale([0, 1], [S - M, 10]);
  const filled = bins.filter((b) => b.count > 0);
  const maxCount = Math.max(...filled.map((b) => b.count));
  return (
    <svg className="chart chart-square" viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Calibration chart: predicted chance of AI against how often such texts really were AI">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <g key={t}>
          <line x1={M} x2={S - 10} y1={y(t)} y2={y(t)} className="grid" />
          <text x={M - 6} y={y(t) + 3} textAnchor="end" className="tick">{Math.round(t * 100)}%</text>
          <text x={x(t)} y={S - M + 14} textAnchor="middle" className="tick">{Math.round(t * 100)}%</text>
        </g>
      ))}
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="diagonal" />
      <path className="roc roc-ai" d={filled.map((b, i) => `${i === 0 ? "M" : "L"} ${x(b.mean_predicted).toFixed(1)} ${y(b.observed).toFixed(1)}`).join(" ")} />
      {filled.map((b) => (
        <circle key={b.low} cx={x(b.mean_predicted)} cy={y(b.observed)} r={3 + 5 * Math.sqrt(b.count / maxCount)} className="dot">
          <title>{`${b.count} texts. Predicted ${Math.round(b.mean_predicted * 100)}%, actually AI ${Math.round(b.observed * 100)}%`}</title>
        </circle>
      ))}
      <text x={S / 2} y={S - 4} textAnchor="middle" className="tick">predicted chance of AI</text>
      <text x={10} y={S / 2} className="tick" transform={`rotate(-90 10 ${S / 2})`} textAnchor="middle">really AI</text>
    </svg>
  );
}
