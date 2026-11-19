import { useEffect, useState } from "react";
import { createBayesCalculation, createPowerSimulation, createSamplingDistribution } from "../api/client.js";
import { Histogram } from "../components/Charts.jsx";
import { Callout } from "../components/ui.jsx";
import { formatNumber, formatPercent } from "../lib/format.js";
import { naturalFrequencies } from "../lib/naturalFrequencies.js";

/** Calls the API shortly after the inputs stop changing, and keeps showing the last answer meanwhile. */
function useLive(call, params) {
  const [state, setState] = useState({ status: "loading" });
  const key = JSON.stringify(params);
  useEffect(() => {
    const controller = new AbortController();
    setState((s) => ({ ...s, status: "loading", error: undefined }));
    const timer = setTimeout(() => {
      call(params, controller.signal)
        .then((data) => setState({ status: "ready", data }))
        .catch((error) => {
          if (error.name !== "AbortError") setState({ status: "error", error });
        });
    }, 250);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps -- `key` already captures params
  }, [key, call]);
  return state;
}

function Slider({ id, label, symbol, value, min, max, step = 1, suffix = "", onChange, format = (v) => v }) {
  return (
    <div className="slider">
      <div className="slider-head">
        <label htmlFor={id}>{label}</label>
        <span className="mono slider-symbol">{symbol}</span>
      </div>
      <div className="slider-controls">
        <input id={id} type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
        <output htmlFor={id} className="slider-out num">{format(value)}{suffix}</output>
      </div>
    </div>
  );
}

function LabCard({ title, takeaway, intro, children }) {
  return (
    <article className="card lab">
      <header>
        <h3>{title}</h3>
        <p className="takeaway takeaway-sm">{takeaway}</p>
        <p className="muted">{intro}</p>
      </header>
      <div className="lab-body">{children}</div>
    </article>
  );
}

// ------------------------------------------------------------------------------------------------ Bayes
const callBayes = (v, signal) => createBayesCalculation({ p_f_given_a: v.pFGivenA / 100, p_f_given_not_a: v.pFGivenNotA / 100, prior_a: v.pA / 100 }, signal);

function FrequencyTree({ f }) {
  const pct = (n) => `${(n / f.total) * 100}%`;
  const cell = (count, tone, label) => (
    <div className={`tree-cell tree-${tone}`} style={{ width: pct(count) }} title={`${label}: ${Math.round(count)}`}>
      {count / f.total > 0.07 ? <span className="num">{Math.round(count)}</span> : null}
    </div>
  );
  return (
    <div className="tree">
      <div className="tree-row">
        <span className="tree-label">All {f.total.toLocaleString()} texts</span>
        <div className="tree-bar">{cell(f.ai, "ai", "AI texts")}{cell(f.human, "human", "Human texts")}</div>
      </div>
      <div className="tree-row">
        <span className="tree-label">Those that show F</span>
        <div className="tree-bar">
          {cell(f.aiWithF, "ai-f", "AI texts with F")}{cell(f.aiWithoutF, "ai-muted", "AI texts without F")}
          {cell(f.humanWithF, "human-f", "Human texts with F")}{cell(f.humanWithoutF, "human-muted", "Human texts without F")}
        </div>
      </div>
    </div>
  );
}

function BayesLab() {
  const [v, setV] = useState({ pA: 50, pFGivenA: 70, pFGivenNotA: 30 }); // the proposal's own example
  const live = useLive(callBayes, v);
  const f = naturalFrequencies({ pA: v.pA / 100, pFGivenA: v.pFGivenA / 100, pFGivenNotA: v.pFGivenNotA / 100 });
  const r = live.data;
  const set = (key) => (x) => setV((p) => ({ ...p, [key]: x }));
  return (
    <LabCard title="Bayes' theorem" takeaway="A strong signal can still mislead when what you are looking for is rare." intro="A = the text is AI. F = a measurement is above a cut-off. Move the sliders and watch P(A | F) change.">
      <div className="lab-controls">
        <Slider id="b-a" label="Share of texts that are AI" symbol="P(A)" value={v.pA} min={0} max={100} suffix="%" onChange={set("pA")} />
        <Slider id="b-fa" label="AI texts that show F" symbol="P(F | A)" value={v.pFGivenA} min={0} max={100} suffix="%" onChange={set("pFGivenA")} />
        <Slider id="b-fn" label="Human texts that show F" symbol="P(F | not A)" value={v.pFGivenNotA} min={0} max={100} suffix="%" onChange={set("pFGivenNotA")} />
      </div>
      <div className="lab-output" aria-live="polite">
        {live.status === "error" ? <Callout tone="error" title={live.error.problem?.title ?? "Cannot calculate"}>{live.error.message}</Callout> : null}
        {r ? (
          <>
            <p className="lab-answer"><span className="lab-answer-value num">{formatNumber(r.posterior * 100, 1)}%</span><span>chance it's AI, given F</span></p>
            <FrequencyTree f={f} />
            <p className="mono math-line">
              P(A | F) = {formatNumber(r.p_f_given_a * r.prior_a, 3)} / {formatNumber(r.p_f, 3)} = {formatNumber(r.posterior, 3)}  ({Math.round(f.aiWithF)} of the {Math.round(f.withF)} texts that show F are AI)
            </p>
          </>
        ) : null}
      </div>
    </LabCard>
  );
}

// ------------------------------------------------------------------------------------------------ sampling
const callSampling = (v, signal) => createSamplingDistribution({ feature: "avg_sentence_length", group: "human", n: v.n, trials: 1500, seed: 7 }, signal);
const normalPdf = (x, mean, sd) => Math.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * Math.sqrt(2 * Math.PI));

function SamplingLab() {
  const [v, setV] = useState({ n: 25 });
  const live = useLive(callSampling, v);
  const r = live.data;
  const width = r ? r.histogram.edges[1] - r.histogram.edges[0] : 1;
  return (
    <LabCard title="Why averages behave: the central limit theorem" takeaway="However skewed the raw values, averages of enough samples form a bell curve that narrows as the sample grows." intro="Real sentence lengths from human passages, resampled 1,500 times.">
      <div className="lab-controls">
        <Slider id="s-n" label="Passages averaged in each sample" symbol="n" value={v.n} min={1} max={200} onChange={(n) => setV({ n })} />
        {r ? (
          <dl className="facts">
            <div><dt>Skew of the raw values</dt><dd className="num">{formatNumber(r.skewness_of_values, 2)}</dd></div>
            <div><dt>Skew of the averages</dt><dd className="num">{formatNumber(r.skewness_of_means, 2)}</dd></div>
            <div><dt>Spread of the averages</dt><dd className="num">{formatNumber(r.sd_of_means, 2)}</dd></div>
            <div><dt>Theory: σ / √n</dt><dd className="num">{formatNumber(r.theoretical_se, 2)}</dd></div>
          </dl>
        ) : null}
      </div>
      <div className="lab-output" aria-live="polite">
        {live.status === "error" ? <Callout tone="error" title="Cannot run the simulation">{live.error.message}</Callout> : null}
        {r ? (
          <div className="lab-charts">
            <figure>
              <Histogram edges={r.values_histogram.edges} counts={r.values_histogram.counts} label="Distribution of the raw sentence lengths" xFormat={(t) => Math.round(t)} />
              <figcaption className="muted">The raw values (skewed)</figcaption>
            </figure>
            <figure>
              <Histogram
                edges={r.histogram.edges}
                counts={r.histogram.counts}
                curve={(x) => r.trials * width * normalPdf(x, r.population_mean, r.theoretical_se)}
                marks={[{ at: r.population_mean, label: "mean" }]}
                label={`Distribution of ${r.trials} sample averages with a normal curve overlaid`}
                xFormat={(t) => formatNumber(t, 1)}
              />
              <figcaption className="muted">{r.trials.toLocaleString()} averages of n = {r.n}, with the normal curve the theorem predicts</figcaption>
            </figure>
          </div>
        ) : null}
      </div>
    </LabCard>
  );
}

// ------------------------------------------------------------------------------------------------ power
const callPower = (v, signal) => createPowerSimulation({ effect_size: v.d, n_per_group: v.n, alpha: 0.05, trials: 1500, seed: 11 }, signal);

function PowerLab() {
  const [v, setV] = useState({ d: 0.5, n: 30 });
  const live = useLive(callPower, v);
  const r = live.data;
  return (
    <LabCard title="p-values and power" takeaway="A real difference can still go unnoticed when the groups are small." intro="1,500 simulated studies in which human and AI groups truly differ by d standard deviations, each tested at the 5% level.">
      <div className="lab-controls">
        <Slider id="p-d" label="True gap between the groups (Cohen's d)" symbol="d" value={v.d} min={0} max={1.5} step={0.05} onChange={(d) => setV((p) => ({ ...p, d }))} format={(x) => x.toFixed(2)} />
        <Slider id="p-n" label="Texts in each group" symbol="n" value={v.n} min={5} max={300} step={5} onChange={(n) => setV((p) => ({ ...p, n }))} />
      </div>
      <div className="lab-output" aria-live="polite">
        {live.status === "error" ? <Callout tone="error" title="Cannot run the simulation">{live.error.message}</Callout> : null}
        {r ? (
          <>
            <p className="lab-answer">
              <span className="lab-answer-value num">{formatPercent(r.empirical_power)}</span>
              <span>{r.effect_size === 0 ? "of studies wrongly find a difference (Type I error, about α = 5%)" : "of studies detect the difference (power)"}</span>
            </p>
            <Histogram
              edges={r.p_value_histogram.edges}
              counts={r.p_value_histogram.counts}
              marks={[{ at: r.alpha, label: "α = 0.05" }]}
              label="Histogram of the p-values from the simulated studies"
              xFormat={(t) => formatNumber(t, 1)}
            />
            <p className="muted">
              Bars left of the line are "significant". Theory predicts {formatPercent(r.analytic_power)}. With no real gap the p-values spread evenly, so 5% land there by chance.
            </p>
          </>
        ) : null}
      </div>
    </LabCard>
  );
}

export default function Labs() {
  return (
    <section id="labs" className="band band-plain" aria-labelledby="labs-title">
      <div className="band-inner">
        <header className="band-head">
          <h2 id="labs-title">Play with the math</h2>
          <p className="muted">Three small experiments from the course, running live on this project's real data.</p>
        </header>
        <div className="steps">
          <BayesLab />
          <SamplingLab />
          <PowerLab />
        </div>
      </div>
    </section>
  );
}
