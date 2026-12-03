import { useEffect, useId, useRef, useState } from "react";
import { analysisStages, READ_STAGE, TIMING_LABELS } from "../flow/stages.js";

// One calm place to look while the work happens: a ring with one arc per stage that fills as the stages finish,
// a counter in the middle, and the current stage's text below (the same idea as the FYP's analysis progress screen).
// MATERIAL: motion is used to show progress; with "reduce motion" on, it jumps instead of animating.
const SIZE = 300;
const MID = SIZE / 2;
const RADIUS = 124;
const GAP_DEG = 12;
const SLOW_AFTER_MS = 8000;

function arcPath(from, to) {
  const point = (deg) => {
    const a = (deg * Math.PI) / 180;
    return `${(MID + RADIUS * Math.cos(a)).toFixed(2)} ${(MID + RADIUS * Math.sin(a)).toFixed(2)}`;
  };
  return `M ${point(from)} A ${RADIUS} ${RADIUS} 0 ${to - from > 180 ? 1 : 0} 1 ${point(to)}`;
}

function useReducedMotion() {
  const [reduced, setReduced] = useState(() => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false);
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    const update = () => setReduced(mq.matches);
    mq.addEventListener?.("change", update);
    return () => mq.removeEventListener?.("change", update);
  }, []);
  return reduced;
}

/**
 * Eases a number toward its target over a fixed time, so the digits tick like a computation. The easing is driven by the
 * clock, not by how many frames were drawn, so it stays correct when the browser throttles animation. Reduced motion jumps.
 */
function useCountUp(target, instant, duration = 500) {
  const [value, setValue] = useState(target);
  const shownRef = useRef(target);
  useEffect(() => {
    if (instant) {
      shownRef.current = target;
      setValue(target);
      return undefined;
    }
    const from = shownRef.current;
    const started = performance.now();
    let frame;
    const step = (now) => {
      const t = Math.min(1, (now - started) / duration);
      shownRef.current = from + (target - from) * (1 - (1 - t) ** 3);
      setValue(shownRef.current);
      if (t < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [target, instant, duration]);
  return Math.round(value);
}

function Ring({ count, filled, failedAt, finished, calm }) {
  const gradient = useId().replace(/:/g, "");
  const sweep = (360 - count * GAP_DEG) / count;
  return (
    <svg className={`ring${finished ? " ring-done" : ""}`} viewBox={`0 0 ${SIZE} ${SIZE}`} aria-hidden="true">
      <defs>
        <linearGradient id={gradient} gradientUnits="userSpaceOnUse" x1="20" y1="150" x2="280" y2="150">
          <stop offset="0" stopColor="var(--human)" />
          <stop offset="1" stopColor="var(--ai)" />
        </linearGradient>
      </defs>
      {Array.from({ length: count }, (_, i) => {
        const from = -90 + GAP_DEG / 2 + i * (sweep + GAP_DEG);
        const d = arcPath(from, from + sweep);
        const failed = failedAt === i;
        const active = !failed && !finished && filled[i] > 0 && filled[i] < 1;
        return (
          <g key={i}>
            <path d={d} className="ring-track" />
            <path
              d={d}
              pathLength="1"
              className={`ring-fill${failed ? " ring-failed" : ""}${active && !calm ? " ring-active" : ""}`}
              stroke={failed ? undefined : `url(#${gradient})`}
              style={{ strokeDasharray: `${failed ? 1 : filled[i]} 1`, opacity: failed || filled[i] > 0 ? 1 : 0 }} // a zero-length round-capped stroke would still draw a dot
            />
          </g>
        );
      })}
    </svg>
  );
}

const Check = () => (
  <svg viewBox="0 0 48 48" className="ring-check" aria-hidden="true">
    <path d="M12 25l8 8 16-18" fill="none" strokeWidth="5" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

/**
 * Props: fileMode (a file is being read first), reading (that read is still going), ready (the result has arrived),
 * error, summary ({ words, passages, timings }), and the handlers. stageMs / finishMs set the pace (0 in tests).
 * featureCount and passageWords come from the trained model, so the stage texts name what is really measured.
 */
export default function ProcessingScreen({ fileMode, reading, ready, error, summary, onDone, onBack, onCancel, stageMs = 600, finishMs = 1100, featureCount, passageWords }) {
  const analysis = analysisStages(featureCount, passageWords);
  const stages = fileMode ? [READ_STAGE, ...analysis] : analysis;
  const count = stages.length;
  const reduced = useReducedMotion();
  const [index, setIndex] = useState(0);
  const [finished, setFinished] = useState(false);
  const [slow, setSlow] = useState(false);
  const onDoneRef = useRef(onDone);
  onDoneRef.current = onDone;

  const holding = fileMode && index === 0 && reading; // wait for the real file read before moving on
  const last = index === count - 1;

  useEffect(() => {
    if (error || finished || holding) return undefined;
    if (last && !ready) return undefined; // the work is not done yet, so stay on the last stage
    const timer = setTimeout(() => (last ? setFinished(true) : setIndex((i) => i + 1)), stageMs);
    return () => clearTimeout(timer);
  }, [error, finished, holding, last, ready, index, stageMs]);

  useEffect(() => {
    if (!finished) return undefined;
    const timer = setTimeout(() => onDoneRef.current?.(), finishMs);
    return () => clearTimeout(timer);
  }, [finished, finishMs]);

  useEffect(() => {
    if (error || finished) return undefined;
    const timer = setTimeout(() => setSlow(true), SLOW_AFTER_MS);
    return () => clearTimeout(timer);
  }, [error, finished]);

  const filled = stages.map((_, i) => (finished || i < index ? 1 : i === index ? 0.5 : 0));
  const percent = useCountUp(finished ? 100 : Math.round(((index + 0.5) / count) * 100), reduced);
  const stage = stages[Math.min(index, count - 1)];

  let kicker = `Step ${index + 1} of ${count}`;
  let title = stage.title;
  let text = stage.text;
  if (finished) {
    kicker = "Finished";
    title = "Analysis finished";
    text = `${summary.words} words in ${summary.passages} ${summary.passages === 1 ? "passage" : "passages"}, scored in ${Math.max(1, Math.round(summary.timings.total))} ms on the server.`;
  } else if (error) {
    kicker = "Stopped";
    title = error.problem?.title ?? "The analysis stopped";
    text = error.message;
  }

  return (
    <section className="processing" aria-labelledby="processing-title" aria-live="polite">
      <div className={`processing-card${error ? " is-error" : ""}`}>
        <div className="ring-wrap">
          <Ring count={count} filled={filled} failedAt={error ? index : null} finished={finished} calm={reduced} />
          <div className="ring-core">
            {finished ? <Check /> : error ? <span className="ring-x" aria-hidden="true">!</span> : (
              <>
                <span className="ring-number num" role="status" aria-label={`${percent} percent`}>{percent}</span>
                <span className="ring-percent" aria-hidden="true">%</span>
              </>
            )}
          </div>
        </div>

        <p className="processing-kicker">{kicker}</p>
        <h2 id="processing-title">{title}</h2>
        <p className="processing-text">{text}</p>

        {finished ? (
          <ul className="timings" aria-label="Time spent in each stage, measured on the server">
            {Object.entries(TIMING_LABELS).map(([key, label]) => (
              <li key={key}><span>{label}</span><strong className="num">{summary.timings[key] < 1 ? "< 1" : Math.round(summary.timings[key])} ms</strong></li>
            ))}
          </ul>
        ) : null}

        <div className="dots" aria-hidden="true">
          {stages.map((s, i) => (
            <span key={s.key} className={i < index || finished ? "dot-done" : i === index ? "dot-now" : ""} />
          ))}
        </div>

        {slow && !finished && !error ? <p className="processing-slow">Taking longer than usual. Large documents can take a little while.</p> : null}

        <div className="processing-actions">
          {finished ? <button type="button" className="btn-primary" onClick={() => onDoneRef.current?.()}>See results</button> : null}
          {error ? <button type="button" className="btn-primary" onClick={onBack}>Back to your text</button> : null}
          {!finished && !error ? <button type="button" className="link-btn" onClick={onCancel}>Cancel</button> : null}
        </div>
      </div>
    </section>
  );
}
