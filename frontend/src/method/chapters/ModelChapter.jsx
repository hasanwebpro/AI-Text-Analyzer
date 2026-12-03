/** Chapter 6 of "How it works". ML STEP 4 (models): Naive Bayes vs full Gaussian vs boosted trees; correlations; distribution fits. */

import { CompareBars, CorrelationGrid } from "../../charts/EvaluationViews.jsx";
import { Disclosure } from "../../components/ui.jsx";
import { formatNumber, formatPercent, formatSigned } from "../../lib/format.js";
import { bestModel, strongestCorrelation } from "../../lib/takeaways.js";
import Chapter from "../Chapter.jsx";
import { labelsOf, lower } from "../helpers.js";

const MODEL_LABELS = { naive_bayes: "Naive Bayes", qda: "Full Gaussian", boosted: "Boosted trees" };

export default function ModelChapter({ report }) {
  const labels = labelsOf(report.features);
  const mc = report.model_comparison;
  const winner = bestModel(mc);
  const strong = strongestCorrelation(report.independence_check);
  const names = report.independence_check.feature_names;
  const fmtI = (v) => Math.round(v).toLocaleString();
  const metric = (key) => Object.keys(MODEL_LABELS).filter((m) => mc[m]).map((m) => ({ label: MODEL_LABELS[m], value: mc[m][key] }));
  const lossMax = Math.max(0.7, ...metric("cv_log_loss").map((r) => r.value));
  return (
    <Chapter
      id="model" number={6} title="Combining the measurements"
      takeaway={`One bell curve per group is too simple here: Naive Bayes is right ${formatPercent(mc.naive_bayes.cv_accuracy)} of the time, ${lower(MODEL_LABELS[winner])} ${formatPercent(mc[winner].cv_accuracy)}. The app scores with the boosted trees and still shows every measurement's share.`}
      why="Naive Bayes, the model in the proposal, assumes each measurement follows a bell curve in each group and that the measurements are independent. Boosted trees add up hundreds of small decision trees, each one correcting the last, so the meaning of one measurement can depend on the others."
    >
      <div className="models">
        <CompareBars title="Accuracy" hint="higher is better" min={0.5} max={1} format={(v) => formatPercent(v)} rows={metric("cv_accuracy")} />
        <CompareBars title="Area under the ROC curve" hint="higher is better" min={0.5} max={1} format={(v) => formatNumber(v, 3)} rows={metric("cv_auc")} />
        <CompareBars title="Log-loss" hint="lower is better" min={0} max={lossMax} lowerIsBetter format={(v) => formatNumber(v, 3)} rows={metric("cv_log_loss")} />
      </div>
      <p className="muted bars-caption">Each study text was scored by a model that never saw it ({mc.cv_folds}-fold cross-validation on whole texts).</p>
      <ul className="points">
        <li><strong>Why the simple models fall short.</strong> The measurements are not independent (the strongest link, between {lower(labels[strong.a])} and {lower(labels[strong.b])} among {strong.group === "ai" ? "AI" : "human"} passages, is r = {formatSigned(strong.r)}), and chapter 4 showed that a gap can flip between kinds of writing.</li>
        <li><strong>Keeping it explainable.</strong> A tree model's score is not a simple sum, so each measurement's share is worked out with Shapley values: switch the measurements on one at a time, in many random orders, and average what each one adds. The shares always add up exactly to the score, which is what “Why this score” draws.</li>
        <li><strong>Honest probabilities.</strong> The raw score is then calibrated (Platt scaling), so that a score of 80% means about 80% of such texts were AI.</li>
      </ul>
      <Disclosure summary="AIC, BIC and parameter counts">
        <div className="table-scroll">
          <table className="data">
            <thead><tr><th scope="col" /><th scope="col" className="r">Naive Bayes</th><th scope="col" className="r">Full Gaussian</th><th scope="col" className="r">Boosted trees</th></tr></thead>
            <tbody>
              <tr><th scope="row">Size</th><td className="r num">{mc.naive_bayes.n_parameters} parameters</td><td className="r num">{mc.qda.n_parameters} parameters</td><td className="r num">{mc.boosted.n_trees} trees, {mc.boosted.max_depth} levels deep</td></tr>
              <tr><th scope="row">AIC (lower is better)</th><td className="r num">{fmtI(mc.naive_bayes.aic)}</td><td className="r num">{fmtI(mc.qda.aic)}</td><td className="r">not defined</td></tr>
              <tr><th scope="row">BIC (lower is better)</th><td className="r num">{fmtI(mc.naive_bayes.bic)}</td><td className="r num">{fmtI(mc.qda.bic)}</td><td className="r">not defined</td></tr>
            </tbody>
          </table>
        </div>
        <p className="muted">AIC and BIC reward fit but charge for every extra parameter. They need a likelihood, which trees do not have, so the three models are compared by cross-validation instead.</p>
      </Disclosure>
      <Disclosure summary="Are the measurements independent? Correlation grids">
        <p className="muted">If they were independent, every number off the diagonal would be near 0. Darker cells mean stronger correlation.</p>
        <div className="corr-stack">
          <CorrelationGrid names={names} labels={labels} matrix={report.independence_check.human} caption="Human passages" />
          <CorrelationGrid names={names} labels={labels} matrix={report.independence_check.ai} caption="AI passages" />
        </div>
      </Disclosure>
      <Disclosure summary="Which distribution fits each measurement?">
        <p className="muted">Naive Bayes models every measurement as normal. We also tried log-normal, gamma and beta curves and ranked them by AIC. KS distance is the largest gap between the data and the curve (smaller is closer). A measurement that is 0 in most passages has no smooth curve; its KS distance is large.</p>
        <div className="table-scroll">
          <table className="data compact">
            <thead><tr><th scope="col">Measurement</th><th scope="col">Best fit, human</th><th scope="col" className="r">KS</th><th scope="col">Best fit, AI</th><th scope="col" className="r">KS</th></tr></thead>
            <tbody>
              {report.features.map((f) => {
                const row = report.distribution_fits[f.name];
                const ks = (g) => row[g].fits.find((x) => x.family === row[g].best)?.ks_statistic;
                return (
                  <tr key={f.name}>
                    <th scope="row">{labels[f.name]}</th>
                    <td>{row.human.best ?? "never varies"}</td><td className="r num">{formatNumber(ks("human"), 3)}</td>
                    <td>{row.ai.best ?? "never varies"}</td><td className="r num">{formatNumber(ks("ai"), 3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Disclosure>
    </Chapter>
  );
}
