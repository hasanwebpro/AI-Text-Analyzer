/** STATS: descriptive statistics drawn as pictures: each group's quartiles, median, mean and whiskers. */
import { linearScale, niceTicks } from "../lib/chartMath.js";

const W = 360;
const ROW = 34;
const PAD = { l: 52, r: 10, t: 6, b: 22 };

/** Box plot for two groups on one shared axis: box = middle 50% (Q1-Q3), line = median, dot = mean, whiskers = 1.5 x IQR. */
export default function BoxPlot({ label, stats }) {
  const groups = [
    { key: "human", name: "Human", s: stats.human },
    { key: "ai", name: "AI", s: stats.ai },
  ];
  const lo = Math.min(...groups.map((g) => g.s.whisker_low));
  const hi = Math.max(...groups.map((g) => g.s.whisker_high));
  const pad = (hi - lo) * 0.04 || 1;
  const ticks = niceTicks(lo - pad, hi + pad, 4);
  const x = linearScale([ticks[0], ticks[ticks.length - 1]], [PAD.l, W - PAD.r]);
  const H = PAD.t + ROW * groups.length + PAD.b;
  const summary = groups.map((g) => `${g.name}: median ${g.s.median.toFixed(2)}, middle half ${g.s.q1.toFixed(2)} to ${g.s.q3.toFixed(2)}`).join(". ");

  return (
    <svg className="box" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Box plot of ${label}. ${summary}`}>
      {ticks.map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={PAD.t} y2={H - PAD.b} className="box-grid" />
          <text x={x(t)} y={H - 6} textAnchor="middle" className="dist-tick">{Number.isInteger(t) ? t : t.toFixed(1)}</text>
        </g>
      ))}
      {groups.map((g, i) => {
        const cy = PAD.t + ROW * i + ROW / 2;
        return (
          <g key={g.key} className={`box-${g.key}`}>
            <text x={PAD.l - 8} y={cy + 4} textAnchor="end" className="box-name">{g.name}</text>
            <line x1={x(g.s.whisker_low)} x2={x(g.s.whisker_high)} y1={cy} y2={cy} className="box-whisker" />
            <line x1={x(g.s.whisker_low)} x2={x(g.s.whisker_low)} y1={cy - 5} y2={cy + 5} className="box-whisker" />
            <line x1={x(g.s.whisker_high)} x2={x(g.s.whisker_high)} y1={cy - 5} y2={cy + 5} className="box-whisker" />
            <rect x={x(g.s.q1)} y={cy - 10} width={Math.max(x(g.s.q3) - x(g.s.q1), 1)} height={20} rx={3} className="box-body" />
            <line x1={x(g.s.median)} x2={x(g.s.median)} y1={cy - 10} y2={cy + 10} className="box-median" />
            <circle cx={x(g.s.mean)} cy={cy} r={3} className="box-mean" />
          </g>
        );
      })}
    </svg>
  );
}
