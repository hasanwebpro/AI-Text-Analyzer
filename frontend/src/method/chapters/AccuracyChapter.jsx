/** Chapter 7 of "How it works". ML STEP 5 (evaluation): accuracy, ROC, calibration, unseen kinds, importance. */

import { CalibrationChart, RocChart } from "../../charts/Charts.jsx";
import { BarRows, ConfusionMatrix, DuoBars } from "../../charts/EvaluationViews.jsx";
import { Callout, Disclosure } from "../../components/ui.jsx";
import { formatNumber, formatPercent, formatSigned } from "../../lib/format.js";
import { sourceLabel, sourceRows, weakestSource } from "../../lib/sources.js";
import { generalisationGap, mostImportant } from "../../lib/takeaways.js";
import Chapter from "../Chapter.jsx";
import { labelsOf, lower } from "../helpers.js";

function StatPanel({ title, value, caption, facts }) {
  return (
    <div className="statpanel">
      <h4>{title}</h4>
      <p className="statpanel-value num">{value}</p>
      <p className="statpanel-caption">{caption}</p>
      <dl className="statpanel-facts">
        {facts.map(([k, v]) => (
          <div key={k}><dt>{k}</dt><dd className="num">{v}</dd></div>
        ))}
      </dl>
    </div>
  );
}

export default function AccuracyChapter({ report }) {
  const ev = report.evaluation;
  const t = ev.text_level;
  const m = ev.length_matched;
  const labels = labelsOf(report.features);
  const cal = report.calibration;
  const important = mostImportant(report.importance);
  const kinds = sourceRows(ev.by_source);
  const weakest = weakestSource(ev.by_source);
  const gap = generalisationGap(ev);
  return (
    <Chapter
      id="accuracy" number={7} title="How accurate is it?"
      takeaway={`Right ${formatPercent(t.confusion.accuracy)} of the time on ${t.n.toLocaleString()} texts it had never seen.${gap ? ` On a kind of writing it never studied, that falls to about ${formatPercent(gap.unseen)}.` : ""}`}
      why={`The test texts were set aside before anything was learned. Equal-length passages (${m.band[0]} to ${m.band[1]} words) check that length is not doing the work.`}
    >
      <div className="panels">
        <StatPanel
          title="As the tool is used" value={formatPercent(t.confusion.accuracy)} caption={`accuracy on ${t.n.toLocaleString()} whole texts`}
          facts={[["AUC", formatNumber(t.auc, 3)], ["AI caught", formatPercent(t.recall)], ["Humans cleared", formatPercent(t.specificity)]]}
        />
        <StatPanel
          title="Equal-length passages" value={formatPercent(m.balanced_accuracy)} caption={`balanced accuracy on ${m.n.toLocaleString()} single passages`}
          facts={[["AUC", formatNumber(m.auc, 3)], ["AI caught", formatPercent(m.recall)], ["Humans cleared", formatPercent(m.specificity)]]}
        />
      </div>
      {kinds.length > 1 ? (
        <div className="by-source">
          <h4 className="sub">Does it work on every kind of writing?</h4>
          <BarRows rows={kinds} min={0.5} max={1} baseline={0.5} format={(v) => formatPercent(v)} />
          <p className="muted bars-caption">Balanced accuracy on unseen texts of each kind: the share of AI texts caught and of human texts cleared, averaged.</p>
        </div>
      ) : null}
      {gap ? (
        <div className="by-source">
          <h4 className="sub">And on a kind of writing it has never studied?</h4>
          <p className="chapter-why">
            The same test texts were scored again by a model trained without their kind of writing. This is the honest preview of a text you paste: it may be unlike anything in the study set.
          </p>
          <DuoBars
            rows={gap.rows.map((r) => ({ label: sourceLabel(r.name), first: r.seen, second: r.unseen }))}
            min={0.3} max={1} mark={0.5} format={(v) => formatPercent(v)}
            firstLabel="kind was studied" secondLabel="kind never studied"
          />
          <p className="muted bars-caption">The line marks 50%, a coin toss. {sourceLabel(gap.worst.name)} is hardest to transfer to ({formatPercent(gap.worst.value)}).</p>
        </div>
      ) : null}
      <div className="check-pair">
        <figure>
          <h4>ROC curve</h4>
          <RocChart curves={[
            { label: "All texts", className: "roc-ink", fpr: t.roc.fpr, tpr: t.roc.tpr, auc: t.auc },
            { label: "Equal length", className: "roc-ai", fpr: m.roc.fpr, tpr: m.roc.tpr, auc: m.auc },
          ]} />
          <figcaption className="muted"><span className="swatch swatch-ink" /> all texts <span className="swatch swatch-ai" /> equal length. Higher and further left is better; the dashed line is guessing.</figcaption>
        </figure>
        <figure>
          <h4>Calibration</h4>
          <CalibrationChart bins={cal.reliability} />
          <figcaption className="muted">When it says 70%, about 70% of those texts are really AI if the dots sit on the diagonal.</figcaption>
        </figure>
      </div>
      <Callout tone="warn" title="The honest reading">
        The tool catches {formatPercent(t.recall)} of AI texts and clears {formatPercent(t.specificity)} of human ones, so about 1 human text in {Math.max(2, Math.round(1 / Math.max(1 - t.specificity, 0.001)))} is wrongly flagged.
        {weakest ? ` It is weakest on ${lower(weakest.label)} (${formatPercent(weakest.value)}).` : ""}
        {gap ? " Accuracy depends on how much the text resembles the study texts, so a score is a clue, never a verdict." : ""}
      </Callout>
      <Disclosure summary="Confusion matrices and which measurements matter">
        <div className="check-pair">
          <div><h4>All {t.n.toLocaleString()} test texts</h4><ConfusionMatrix evaluation={t.confusion} /></div>
          <div><h4>{m.n.toLocaleString()} equal-length passages</h4><ConfusionMatrix evaluation={m.confusion} /></div>
        </div>
        <h4 className="sub">How far the AUC falls when one measurement is scrambled (from {formatNumber(report.importance.baseline.auc, 3)})</h4>
        <BarRows
          rows={important.map((r) => ({ label: labels[r.feature], value: r.auc_drop }))}
          min={0} max={Math.max(0.05, important[0]?.auc_drop ?? 0.05)} baseline={0} format={(v) => formatSigned(-v * 100, 1)}
        />
        <p className="muted">
          Permutation importance: shuffling one column among the test passages breaks its link with the answer but keeps its values. The fall is in AUC points.
          Calibration changed log-loss from {formatNumber(cal.test_before.log_loss, 3)} to {formatNumber(cal.test_after.log_loss, 3)} and calibration error from {formatNumber(cal.test_before.ece, 3)} to {formatNumber(cal.test_after.ece, 3)}.
          Intervals by bootstrap: AUC {formatNumber(t.auc_ci_low, 3)} to {formatNumber(t.auc_ci_high, 3)} (all texts) and {formatNumber(m.auc_ci_low, 3)} to {formatNumber(m.auc_ci_high, 3)} (equal length).
        </p>
      </Disclosure>
    </Chapter>
  );
}
