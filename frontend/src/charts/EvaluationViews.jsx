/** ML STEP 5 (evaluation) and STATS: confusion matrix, correlation grid, model comparison and effect sizes. */
import { formatNumber, formatSigned } from "../lib/format.js";

/** 2x2 table of what the model said versus what each text really was, on texts it had never seen. */
export function ConfusionMatrix({ evaluation: e }) {
  const total = e.true_positive + e.false_negative + e.true_negative + e.false_positive;
  const cell = (count, tone, title, note) => (
    <td className={`cm-cell cm-${tone}`} style={{ "--share": tone === "bad" ? Math.min(count / total, 0.15) : count / total }}>
      <span className="cm-count num">{count.toLocaleString()}</span>
      <span className="cm-title">{title}</span>
      <span className="cm-note">{note}</span>
    </td>
  );
  return (
    <table className="cm">
      <caption className="visually-hidden">Confusion matrix on the held-out test texts</caption>
      <thead>
        <tr>
          <td />
          <th scope="col">Model said: human</th>
          <th scope="col">Model said: AI</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row">Really human</th>
          {cell(e.true_negative, "good", "Correct", "human called human")}
          {cell(e.false_positive, "bad", "False alarm", "human wrongly flagged as AI")}
        </tr>
        <tr>
          <th scope="row">Really AI</th>
          {cell(e.false_negative, "bad", "Missed", "AI called human")}
          {cell(e.true_positive, "good", "Correct", "AI called AI")}
        </tr>
      </tbody>
    </table>
  );
}

/** Horizontal bars for a list of {label, value, note}. Values may be negative (drawn leftwards from zero). */
export function BarRows({ rows, min = 0, max = 1, format = (v) => formatNumber(v, 3), baseline }) {
  const span = max - min;
  const at = (v) => ((Math.min(Math.max(v, min), max) - min) / span) * 100;
  const zero = at(baseline ?? 0);
  return (
    <ul className="bars">
      {rows.map((row) => {
        const end = at(row.value);
        return (
          <li key={row.label} className="bars-row">
            <span className="bars-label">{row.label}</span>
            <span className="bars-track">
              <span className="bars-fill" style={{ left: `${Math.min(zero, end)}%`, width: `${Math.abs(end - zero)}%` }} />
              <span className="bars-zero" style={{ left: `${zero}%` }} />
            </span>
            <span className="bars-value num">{format(row.value)}</span>
            {row.note ? <span className="bars-note muted">{row.note}</span> : null}
          </li>
        );
      })}
    </ul>
  );
}

/**
 * Correlation matrix as a shaded table. Strong off-diagonal values mean the measurements are NOT independent.
 * Columns are numbered and the rows carry the names, so the grid stays readable with many measurements.
 */
export function CorrelationGrid({ names, labels, matrix, caption }) {
  return (
    <div className="table-scroll">
      <table className="corr">
        <caption>{caption}</caption>
        <thead>
          <tr>
            <td />
            {names.map((n, i) => (
              <th key={n} scope="col" title={labels[n]}>{i + 1}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {names.map((rowName, i) => (
            <tr key={rowName}>
              <th scope="row"><span className="corr-no num">{i + 1}</span> {labels[rowName]}</th>
              {names.map((colName, j) => {
                const r = matrix[i][j];
                return (
                  <td key={colName} className={i === j ? "corr-self" : "corr-cell num"} style={{ "--strength": i === j ? 0 : Math.abs(r) }} title={i === j ? undefined : `${labels[rowName]} and ${labels[colName]}: r = ${r.toFixed(2)}`}>
                    {i === j ? "" : (r >= 0 ? "" : "−") + Math.abs(r).toFixed(1).replace(/^0/, "")}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Several models compared on one metric: one bar each, the best one in bold. `lowerIsBetter` flips the winner. */
export function CompareBars({ title, hint, rows, min, max, format, lowerIsBetter = false }) {
  const at = (v) => `${Math.max(0, Math.min(1, (v - min) / (max - min))) * 100}%`;
  const best = rows.reduce((a, b) => ((lowerIsBetter ? b.value < a.value : b.value > a.value) ? b : a));
  return (
    <div className="model-bars">
      <h4>{title}</h4>
      {rows.map((row) => (
        <div key={row.label} className={`pair-row${row === best ? " pair-win" : ""}`}>
          <span className="pair-name">{row.label}</span>
          <span className="pair-track"><span className={`pair-fill pair-${row === best ? "ai" : "grey"}`} style={{ width: at(row.value) }} /></span>
          <span className="pair-value num">{format(row.value)}</span>
        </div>
      ))}
      {hint ? <p className="muted pair-hint">{hint}</p> : null}
    </div>
  );
}

/** Two bars per row on a shared scale, e.g. accuracy on a kind of writing when it was studied and when it never was. */
export function DuoBars({ rows, min = 0, max = 1, mark, format = (v) => formatNumber(v, 2), firstLabel, secondLabel }) {
  const at = (v) => `${Math.max(0, Math.min(1, (v - min) / (max - min))) * 100}%`;
  const bar = (value, tone, label) => (
    <span className="duo-bar">
      <span className="duo-track">
        <span className={`duo-fill duo-${tone}`} style={{ width: at(value) }} />
        {mark !== undefined ? <span className="duo-chance" style={{ left: at(mark) }} /> : null}
      </span>
      <span className="duo-value num">{format(value)}<span className="visually-hidden"> {label}</span></span>
    </span>
  );
  return (
    <div className="duo">
      <p className="duo-key" aria-hidden="true">
        <span><i className="duo-seen" />{firstLabel}</span>
        <span><i className="duo-unseen" />{secondLabel}</span>
      </p>
      <ul className="duo">
        {rows.map((row) => (
          <li key={row.label} className="duo-row">
            <span className="duo-label">{row.label}</span>
            <span className="duo-bars">
              {bar(row.first, "seen", firstLabel)}
              {bar(row.second, "unseen", secondLabel)}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/**
 * Effect size of every measurement within each kind of writing. A row whose cells change colour is a measurement
 * that means one thing in one kind of writing and the opposite in another.
 */
export function EffectGrid({ rows, kinds, kindLabel }) {
  return (
    <div className="table-scroll">
      <table className="effects">
        <thead>
          <tr>
            <td />
            {kinds.map((k) => (
              <th key={k} scope="col">{kindLabel(k)}</th>
            ))}
            <th scope="col">Same way?</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label}>
              <th scope="row">{row.label}</th>
              {kinds.map((k) => {
                const d = row.byKind[k];
                const tone = d === undefined || Math.abs(d) < 0.1 ? "flat" : d > 0 ? "human" : "ai";
                return (
                  <td key={k} className={`effect-cell effect-${tone} num`} style={{ "--strength": Math.min(Math.abs(d ?? 0), 1.2) / 1.2 }}>
                    {d === undefined ? "–" : formatSigned(d, 1)}
                  </td>
                );
              })}
              <td className={row.consistent ? "effect-same" : "effect-flips"}>{row.consistent ? "Yes" : "Flips"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
