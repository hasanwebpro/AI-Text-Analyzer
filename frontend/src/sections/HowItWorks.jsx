import { useModel } from "../api/ModelContext.jsx";
import BoxPlot from "../components/BoxPlot.jsx";
import { CalibrationChart, RocChart } from "../components/Charts.jsx";
import { BarRows, CompareBars, ConfusionMatrix, CorrelationGrid, DuoBars, EffectGrid } from "../components/EvaluationViews.jsx";
import FeatureDistribution from "../components/FeatureDistribution.jsx";
import { Callout, Disclosure, GroupKey, Spinner } from "../components/ui.jsx";
import { formatNumber, formatPercent, formatPValue, formatSigned, oddsPhrase } from "../lib/format.js";
import { sourceLabel, sourceRows, weakestSource } from "../lib/sources.js";
import {
  bestModel,
  effectConsistency,
  effectCounts,
  familyWiseError,
  generalisationGap,
  largestEffect,
  largestLengthGap,
  mostImportant,
  strongestCorrelation,
} from "../lib/takeaways.js";
import { useActiveSection } from "../lib/useActiveSection.js";

const CHAPTERS = [
  { id: "data", label: "Data" },
  { id: "features", label: "Measures" },
  { id: "describe", label: "Compare" },
  { id: "test", label: "Tests" },
  { id: "probability", label: "Bayes" },
  { id: "model", label: "Models" },
  { id: "accuracy", label: "Accuracy" },
  { id: "limits", label: "Limits" },
];
const CHAPTER_IDS = CHAPTERS.map((c) => c.id);
const CLEAREST_SHOWN = 6;
const WORDS_SHOWN = 8;
const MODEL_LABELS = { naive_bayes: "Naive Bayes", qda: "Full Gaussian", boosted: "Boosted trees" };

const labelsOf = (features) => Object.fromEntries(features.map((f) => [f.name, f.label]));
const lower = (s) => s.toLowerCase();
const meanDigits = (v) => (Math.abs(v) < 10 ? 2 : 1); // small values need the second decimal to show a difference
const byEffect = (report) => [...report.features].sort((a, b) => Math.abs(report.hypothesis_tests[b.name].cohens_d) - Math.abs(report.hypothesis_tests[a.name].cohens_d));

/** One chapter of the method: a headline you can read in a glance, one visual, and the detail tucked away. Numbered because the steps are a sequence. */
function Chapter({ id, number, title, takeaway, why, children }) {
  return (
    <section id={id} className="card chapter" aria-labelledby={`${id}-title`}>
      <header className="chapter-head">
        <span className="chapter-no" aria-hidden="true">{number}</span>
        <h3 id={`${id}-title`}>{title}</h3>
      </header>
      <p className="takeaway">{takeaway}</p>
      {why ? <p className="chapter-why">{why}</p> : null}
      {children}
    </section>
  );
}

function ChapterNav() {
  const active = useActiveSection(CHAPTER_IDS);
  return (
    <nav className="chapter-nav" aria-label="Chapters of the method">
      {CHAPTERS.map((c, i) => (
        <a key={c.id} href={`#${c.id}`} className={c.id === active ? "chapter-link chapter-link-on" : "chapter-link"} aria-current={c.id === active ? "true" : undefined}>
          <span className="num">{i + 1}</span>{c.label}
        </a>
      ))}
    </nav>
  );
}

// ------------------------------------------------------------------------------------------------ 1
function DataChapter({ report }) {
  const { split, source, settings, length_confound: lc } = report;
  const c = source.cleaning;
  const kinds = Object.keys(split.by_source ?? {});
  const gap = largestLengthGap(lc);
  const several = kinds.length > 1;
  return (
    <Chapter
      id="data" number={1} title="The data"
      takeaway={`${c.rows_out.toLocaleString()} texts${several ? ` from ${kinds.length} kinds of writing` : ""}, split 80/20 before anything was learned. Every text is cut into passages of about ${settings.passage_words} words, so length cannot decide the answer.`}
    >
      <ul className="statrow">
        <li><strong className="num">{split.train_rows.toLocaleString()}</strong><span>study texts the model learned from</span></li>
        <li><strong className="num">{split.test_rows.toLocaleString()}</strong><span>unseen test texts, used once at the end</span></li>
        <li><strong className="num">{(split.train_passages ?? 0).toLocaleString()}</strong><span>passages measured in the study texts</span></li>
      </ul>
      <Callout tone="warn" title="Why passages and not whole texts">
        {gap.name ? `In ${lower(sourceLabel(gap.name))}, human` : "Human"} texts average {Math.round(gap.human)} words and AI texts {Math.round(gap.ai)}. Scored whole, a text could be recognised by its length alone.
        Scored in equal passages, only the writing counts.
      </Callout>
      <Disclosure summary="Show the numbers">
        {several ? (
          <div className="table-scroll">
            <table className="data">
              <thead><tr><th scope="col">Kind of writing</th><th scope="col" className="r">Study texts</th><th scope="col" className="r">Test texts</th></tr></thead>
              <tbody>
                {Object.entries(split.by_source).map(([name, n]) => (
                  <tr key={name}><th scope="row">{sourceLabel(name)}</th><td className="r num">{n.train.toLocaleString()}</td><td className="r num">{n.test.toLocaleString()}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
        <div className="table-scroll">
          <table className="data">
            <thead><tr><th scope="col">Group</th><th scope="col" className="r">Study texts</th><th scope="col" className="r">Test texts</th><th scope="col" className="r">Test passages</th></tr></thead>
            <tbody>
              {["human", "ai"].map((g) => (
                <tr key={g}>
                  <th scope="row"><GroupKey group={g} /></th>
                  <td className="r num">{split.train_counts[g].toLocaleString()}</td>
                  <td className="r num">{split.test_counts[g].toLocaleString()}</td>
                  <td className="r num">{split.test_passages[g].toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted">
          Source: {source.name}, {c.rows_in.toLocaleString()} rows. Removed {c.empty_removed} empty, {c.duplicates_removed} duplicate and {c.too_short_removed} texts under {settings.min_words} words.
          The split is random but repeatable (seed {settings.seed}) and keeps the mix of {several ? "kinds of writing and of " : ""}human and AI texts equal in both parts.
        </p>
      </Disclosure>
    </Chapter>
  );
}

// ------------------------------------------------------------------------------------------------ 2
function FeaturesChapter({ report }) {
  const byName = Object.fromEntries(report.features.map((f) => [f.name, f]));
  const families = report.feature_families ?? [{ key: "all", label: "Measurements", features: report.features.map((f) => f.name) }];
  const n = report.features.length;
  return (
    <Chapter
      id="features" number={2} title={`${n} things measured in every passage`}
      takeaway={`Each passage becomes ${n} numbers in ${families.length} families. Statistics can then summarise, compare and model them.`}
    >
      {families.map((family) => (
        <div key={family.key} className="family-block">
          <h4 className="family-name">{family.label}</h4>
          <ul className="fgrid">
            {family.features.filter((name) => byName[name]).map((name) => {
              const f = byName[name];
              return (
                <li key={name}>
                  <h4>{f.label}</h4>
                  <p className="fgrid-unit">{f.unit}</p>
                  <p>{f.idea}</p>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
      <Disclosure summary="How each one is calculated">
        <div className="table-scroll">
          <table className="data compact">
            <thead><tr><th scope="col">Measurement</th><th scope="col">Formula</th></tr></thead>
            <tbody>
              {report.features.map((f) => (
                <tr key={f.name}><th scope="row">{f.label}</th><td>{f.formula}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </Disclosure>
    </Chapter>
  );
}

// ------------------------------------------------------------------------------------------------ 3
function DescribeChapter({ report }) {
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

// ------------------------------------------------------------------------------------------------ 4
function TestChapter({ report }) {
  const labels = labelsOf(report.features);
  const rows = byEffect(report).map((f) => ({ f, t: report.hypothesis_tests[f.name] }));
  const counts = effectCounts(report);
  const consistency = effectConsistency(report.effects_by_source);
  const kinds = Object.keys(report.split.by_source ?? {});
  const span = Math.max(1.5, Math.ceil(Math.max(...rows.map((r) => Math.abs(r.t.cohens_d))) * 2) / 2);
  return (
    <Chapter
      id="test" number={4} title="Do the groups really differ?"
      takeaway={`${counts.meaningful} of ${counts.total} measurements differ by enough to matter. ${counts.significant === counts.total ? `All ${counts.total}` : `${counts.significant} of ${counts.total}`} are statistically significant, but with thousands of passages significance alone is easy to earn.`}
      why="Welch's t-test asks: if human and AI passages truly had the same average, how surprising would a gap this big be? Cohen's d shows how big the gap is, in standard deviations."
    >
      <BarRows
        rows={rows.map(({ f, t }) => ({ label: labels[f.name], value: t.cohens_d, note: `${t.effect_label} effect` }))}
        min={-span} max={span} baseline={0} format={(v) => formatSigned(v)}
      />
      <p className="muted bars-caption">Cohen's d: right of the line means humans score higher, left means AI scores higher. About 0.2 is small, 0.5 medium, 0.8 large.</p>
      <ul className="points">
        <li><strong>Holm correction.</strong> {counts.total} tests at 5% give about a {formatPercent(familyWiseError(counts.total))} chance of at least one false alarm, so every p-value is adjusted for the number of tests.</li>
        <li><strong>A rank test as a second opinion.</strong> The Mann-Whitney test compares ranks, so it does not assume a bell curve and a few extreme passages cannot sway it.</li>
      </ul>
      {consistency.total && kinds.length > 1 ? (
        <>
          <h4 className="sub">Does a gap point the same way in every kind of writing?</h4>
          <p className="chapter-why">
            Only {consistency.consistent} of {consistency.total} do. The others flip: a value that suggests AI in one kind of writing suggests a person in another.
            A single average hides that, which is why the overall gaps above look small and why a simple model struggles (chapter 6).
          </p>
          <EffectGrid
            kinds={kinds} kindLabel={sourceLabel}
            rows={consistency.rows.map((r) => ({ label: labels[r.name], byKind: r.byKind, consistent: r.consistent }))}
          />
          <p className="muted">Each cell is Cohen's d inside one kind of writing. Blue: humans score higher. Purple: AI scores higher.</p>
        </>
      ) : null}
      <Disclosure summary="Show the full test table">
        <div className="table-scroll">
          <table className="data compact">
            <thead>
              <tr><th scope="col">Measurement</th><th scope="col" className="r">Human − AI</th><th scope="col" className="r">95% interval</th><th scope="col" className="r">t</th><th scope="col" className="r">d</th><th scope="col" className="r">p (Holm)</th><th scope="col" className="r">p (rank test)</th></tr>
            </thead>
            <tbody>
              {rows.map(({ f, t }) => (
                <tr key={f.name}>
                  <th scope="row">{labels[f.name]}</th>
                  <td className="r num">{formatSigned(t.mean_difference)}</td>
                  <td className="r num">{formatNumber(t.ci_low)} to {formatNumber(t.ci_high)}</td>
                  <td className="r num">{formatSigned(t.t_statistic, 1)}</td>
                  <td className="r num">{formatSigned(t.cohens_d)}</td>
                  <td className="r num">{formatPValue(t.p_holm)}</td>
                  <td className="r num">{formatPValue(t.mann_whitney_p)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mono math-line">t = (M₁ − M₂) / √(s₁²/n₁ + s₂²/n₂)</p>
      </Disclosure>
    </Chapter>
  );
}

// ------------------------------------------------------------------------------------------------ 5
function WordTable({ title, rows, side }) {
  return (
    <div>
      <h4>{title}</h4>
      <table className="data compact">
        <thead>
          <tr><th scope="col">Word</th><th scope="col" className="r">Human</th><th scope="col" className="r">AI</th><th scope="col" className="r">One use is</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.word}>
              <th scope="row">{r.word}</th>
              <td className="r num">{formatNumber(r.human_per_10k, 1)}</td>
              <td className="r num">{formatNumber(r.ai_per_10k, 1)}</td>
              <td className={`r num evidence-${side}`}>{oddsPhrase(r.evidence)} {side === "ai" ? "AI" : "human"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function BayesChapter({ report }) {
  const labels = labelsOf(report.features);
  const top = largestEffect(report);
  const b = report.single_feature_bayes[top.name];
  const table = report.word_table;
  const words = table?.rows ?? [];
  const strongestAi = words[0];
  return (
    <Chapter
      id="probability" number={5} title="From evidence to probability"
      takeaway="Bayes' theorem turns “how common is this among AI passages?” into “how likely is AI, given this?”. Plain counting gives exactly the same answer."
    >
      {b.posterior !== null ? (
        <div className="equation" role="group" aria-label={`Bayes' theorem for ${lower(labels[top.name])}`}>
          <p className="equation-for">
            Take <strong>A</strong> = “the passage is AI” and <strong>F</strong> = “{lower(labels[top.name])} is above {formatNumber(b.cutoff, meanDigits(b.cutoff))}”.
          </p>
          <div className="equation-line num">
            <span className="eq-term"><small>P(F | A)</small>{formatNumber(b.p_f_given_a, 3)}</span>
            <span className="eq-op">×</span>
            <span className="eq-term"><small>P(A)</small>{formatNumber(b.prior_a, 3)}</span>
            <span className="eq-op">÷</span>
            <span className="eq-term"><small>P(F)</small>{formatNumber(b.p_f, 3)}</span>
            <span className="eq-op">=</span>
            <span className="eq-term eq-result"><small>P(A | F)</small>{formatNumber(b.posterior, 3)}</span>
          </div>
          <p className="muted">By counting (AI passages above the cut-off ÷ all passages above it): {formatNumber(b.direct_posterior, 3)}. Same number, two routes. Try your own numbers in “Play with the math” below.</p>
        </div>
      ) : null}

      {words.length ? (
        <>
          <h4 className="sub">The same idea, one word at a time</h4>
          <p className="chapter-why">
            In 1964 Mosteller and Wallace settled who wrote the disputed Federalist Papers by counting everyday words and applying Bayes' theorem. The “everyday-word evidence”
            measurement does the same: for each of {words.length} common words it compares how often AI texts and human texts use it.
            {strongestAi ? ` “${strongestAi.word}” appears ${formatNumber(strongestAi.ai_per_10k, 1)} times per 10,000 words in AI text but ${formatNumber(strongestAi.human_per_10k, 1)} in human text, so each use makes AI ${oddsPhrase(strongestAi.evidence)} more likely.` : ""}
          </p>
          <div className="wordtable">
            <WordTable title="Leans AI most" rows={words.slice(0, WORDS_SHOWN)} side="ai" />
            <WordTable title="Leans human most" rows={words.slice(-WORDS_SHOWN).reverse()} side="human" />
          </div>
          <p className="muted">
            Uses per 10,000 words in the study texts ({table.ai_total.toLocaleString()} AI words, {table.human_total.toLocaleString()} human words).
            Only words found in at least {formatPercent(table.min_share)} of the texts of {table.kinds_of_writing > 1 ? `every one of the ${table.kinds_of_writing} kinds of writing` : "the corpus"} are counted,
            so a topic word such as “patients” cannot give a text away.
          </p>
        </>
      ) : null}

      <Disclosure summary={`Bayes' theorem for all ${report.features.length} measurements`}>
        <div className="table-scroll">
          <table className="data compact">
            <thead>
              <tr><th scope="col">Measurement</th><th scope="col" className="r">Cut-off</th><th scope="col" className="r">P(F | A)</th><th scope="col" className="r">P(F | not A)</th><th scope="col" className="r">P(F)</th><th scope="col" className="r">P(A | F)</th><th scope="col" className="r">By counting</th></tr>
            </thead>
            <tbody>
              {report.features.map((f) => {
                const row = report.single_feature_bayes[f.name];
                if (row.posterior === null) return null;
                return (
                  <tr key={f.name}>
                    <th scope="row">{labels[f.name]}</th>
                    <td className="r num">{formatNumber(row.cutoff)}</td><td className="r num">{formatNumber(row.p_f_given_a, 3)}</td>
                    <td className="r num">{formatNumber(row.p_f_given_not_a, 3)}</td><td className="r num">{formatNumber(row.p_f, 3)}</td>
                    <td className="r num strong">{formatNumber(row.posterior, 3)}</td><td className="r num">{formatNumber(row.direct_posterior, 3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mono math-line">P(A | F) = P(F | A) × P(A) / P(F),  P(F) = P(F | A) P(A) + P(F | not A) P(not A)</p>
      </Disclosure>
      {words.length ? (
        <Disclosure summary="How the word probabilities are calculated">
          <p className="mono math-line">P(word | group) = (times the word appears in the group's texts + 1) / (all words in the group's texts + {words.length + 1})</p>
          <p className="mono math-line">evidence(word) = ln P(word | AI) − ln P(word | human)</p>
          <ul className="points">
            <li><strong>The “+ 1”.</strong> Add-one (Laplace) smoothing: a word never seen in one group gets a small probability instead of zero, so no single word can be infinite evidence.</li>
            <li><strong>The “+ {words.length + 1}”.</strong> One slot for each of the {words.length} words and one shared slot for any other word, so each group's probabilities add up to 1.</li>
            <li><strong>No peeking.</strong> While learning, a text is always measured with a table counted without that text and its neighbours (cross-fitting). Otherwise the table would already know the text's label.</li>
          </ul>
        </Disclosure>
      ) : null}
    </Chapter>
  );
}

// ------------------------------------------------------------------------------------------------ 6
function ModelChapter({ report }) {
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

// ------------------------------------------------------------------------------------------------ 7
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

function AccuracyChapter({ report }) {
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

// ------------------------------------------------------------------------------------------------ 8
function LimitsChapter({ report }) {
  const gap = generalisationGap(report.evaluation);
  const kinds = Object.keys(report.split.by_source ?? {});
  return (
    <Chapter id="limits" number={8} title="Limits to state in the report" takeaway="A statistic is only as good as the data and the assumptions behind it.">
      <ul className="limits">
        <li>
          The model knows {kinds.length > 1 ? `${kinds.length} kinds of writing` : "one dataset"}: {kinds.map((k) => lower(sourceLabel(k))).join(", ")}.
          {gap ? ` On a kind it never studied, accuracy fell from ${formatPercent(gap.seen)} to ${formatPercent(gap.unseen)} on average.` : ""} Emails, chat messages and social posts are not covered and may be judged poorly.
        </li>
        <li>Only English is judged. Text the model cannot read (another language, a code listing, gibberish) is reported as “Can't tell” with a note, never given a verdict.</li>
        <li>The AI texts are answers, abstracts, essays, news articles and stories from a handful of systems (ChatGPT in 2022, five newer models in 2024). AI text written in the first person, or edited by a person afterwards, is likely to be missed.</li>
        <li>Language models change. The AI texts here were generated before the study; newer models write differently, so the rules learned can go out of date.</li>
        <li>Formal human writing (student essays, encyclopedia or textbook prose) is the most likely to be wrongly flagged, because it shares the measured habits of AI text.</li>
        <li>Passages from one text are related to each other, so the confidence range of a long text is narrower than it should be.</li>
        <li>The score is an estimate, never proof, and must not be used alone to accuse anyone.</li>
      </ul>
    </Chapter>
  );
}

export default function HowItWorks() {
  const { status, report, reload } = useModel();
  return (
    <section id="how-it-works" className="band" aria-labelledby="how-title">
      <div className="band-inner">
        <header className="band-head">
          <h2 id="how-title">How it works</h2>
          <p className="muted">Every number above comes from these steps, computed from the trained model, in the order of the project proposal.</p>
        </header>
        {status === "loading" ? <Spinner label="Loading the statistics" /> : null}
        {status === "error" ? (
          <Callout tone="error" title="Could not load the statistics">
            The server did not answer. <button type="button" className="link-btn" onClick={reload}>Try again</button>
          </Callout>
        ) : null}
        {status === "ready" ? (
          <>
            <ChapterNav />
            <div className="steps">
              <DataChapter report={report} />
              <FeaturesChapter report={report} />
              <DescribeChapter report={report} />
              <TestChapter report={report} />
              <BayesChapter report={report} />
              <ModelChapter report={report} />
              <AccuracyChapter report={report} />
              <LimitsChapter report={report} />
            </div>
          </>
        ) : null}
      </div>
    </section>
  );
}
