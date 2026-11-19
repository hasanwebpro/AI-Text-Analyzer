/** Geometry helpers for the SVG charts. Pure functions, so they can be unit-tested without a DOM. */

export function linearScale([d0, d1], [r0, r1], { clamp = false } = {}) {
  if (d1 === d0) return () => (r0 + r1) / 2;
  return (x) => {
    let t = (x - d0) / (d1 - d0);
    if (clamp) t = Math.min(1, Math.max(0, t));
    return r0 + t * (r1 - r0);
  };
}

export function binCenters(edges) {
  return edges.slice(0, -1).map((edge, i) => (edge + edges[i + 1]) / 2);
}

/** Point on a half-circle gauge for a probability: 0 is the left end, 0.5 the top, 1 the right end. */
export function gaugePoint(probability, cx, cy, radius) {
  const p = Math.min(1, Math.max(0, probability));
  const angle = Math.PI * (1 - p);
  return [cx + radius * Math.cos(angle), cy - radius * Math.sin(angle)];
}

/** 3-point moving average: smooths histogram bars into a readable density curve (ends keep their own weight). */
export function smooth3(values) {
  return values.map((v, i) => {
    const left = values[i - 1] ?? v;
    const right = values[i + 1] ?? v;
    return (left + 2 * v + right) / 4;
  });
}

/** Numerically stable logistic function: the inverse of log-odds. */
export function logOddsToProbability(x) {
  if (x >= 0) return 1 / (1 + Math.exp(-x));
  const e = Math.exp(x);
  return e / (1 + e);
}

const NEUTRAL_BAND = 0.05;

export function evidenceDirection(evidence) {
  if (Math.abs(evidence) < NEUTRAL_BAND) return "neutral";
  return evidence > 0 ? "ai" : "human";
}

/**
 * The bars of the Evidence Ledger. The score starts at a typical passage's log-odds, then each measurement adds or removes
 * evidence, strongest first. Past `limit` rows the smaller measurements are folded into one bar, so the total stays exact.
 * Every bar runs from `start` to `end` on the log-odds axis; the last bar is the total.
 */
export function ledgerSteps(baselineLogOdds, contributions, limit = Infinity) {
  const ranked = [...contributions].sort((a, b) => Math.abs(b.evidence) - Math.abs(a.evidence));
  const steps = [{ kind: "start", label: "A typical passage", start: 0, end: baselineLogOdds }];
  let running = baselineLogOdds;
  for (const c of ranked.slice(0, limit)) {
    const start = running;
    running += c.evidence;
    steps.push({ kind: "evidence", feature: c.feature, label: c.label ?? c.feature, start, end: running, direction: evidenceDirection(c.evidence) });
  }
  const rest = ranked.slice(limit);
  if (rest.length) {
    const start = running;
    running += rest.reduce((sum, c) => sum + c.evidence, 0);
    steps.push({ kind: "rest", label: `${rest.length} smaller measurements`, count: rest.length, start, end: running, direction: evidenceDirection(running - start) });
  }
  steps.push({ kind: "total", label: "Total evidence", start: 0, end: running });
  return steps;
}

/** Round axis ticks (1, 2 or 5 times a power of ten) that cover [min, max]. */
export function niceTicks(min, max, approxCount = 5) {
  const rawStep = Math.max((max - min) / approxCount, 1e-9);
  const magnitude = 10 ** Math.floor(Math.log10(rawStep));
  const step = [1, 2, 5, 10].map((m) => m * magnitude).find((s) => s >= rawStep);
  const first = Math.floor(min / step) * step;
  const last = Math.ceil(max / step) * step;
  const ticks = [];
  for (let v = first; v <= last + step / 1e6; v += step) ticks.push(Math.round(v / step) * step);
  return ticks;
}
