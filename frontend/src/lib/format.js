/** Number formatting shared by every page, so the same value always reads the same way. */

const MINUS = "−";

/** Probability as a percentage. Never prints 0% or 100%: a statistical score is never certain. */
export function formatPercent(probability) {
  if (probability >= 0.9995) return "> 99.9%";
  if (probability < 0.0005) return "< 0.1%";
  return `${(probability * 100).toFixed(1)}%`;
}

/** The big headline number: a whole percent, and never 0% or 100%. */
export function formatScore(probability) {
  if (probability >= 0.995) return "> 99%";
  if (probability < 0.005) return "< 1%";
  return `${Math.round(probability * 100)}%`;
}

/** p-values underflow to 0 for huge samples; report them as an inequality instead. */
export function formatPValue(p) {
  if (p === 0 || p < 0.0001) return "< 0.0001";
  return p.toPrecision(2);
}

export function formatNumber(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(value)) return "–";
  return value.toFixed(digits);
}

export function formatSigned(value, digits = 2) {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text; // rounds to nothing: no sign, so "-0.0" never appears
  return `${value > 0 ? "+" : MINUS}${text}`;
}

/** Log-odds (natural log) as a plain odds multiplier, e.g. 1.17 -> "3.2×". */
export function oddsPhrase(logOdds) {
  const factor = Math.exp(Math.abs(logOdds));
  return factor > 100 ? "> 100×" : `${factor.toFixed(1)}×`;
}
