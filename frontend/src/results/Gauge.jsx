import { useEffect, useState } from "react";
import { formatScore } from "../lib/format.js";

const R = 100;
const CX = 120;
const CY = 118;
const ARC = `M ${CX - R} ${CY} A ${R} ${R} 0 0 1 ${CX + R} ${CY}`;
const LENGTH = Math.PI * R;

/**
 * The headline number on a half-circle that runs from human (blue) to AI (purple).
 * It fills once when the result arrives: the single animated moment on the page.
 *
 * STATS: the number is the calibrated probability P(AI | text).
 */
export default function Gauge({ probability }) {
  const [shown, setShown] = useState(0);
  useEffect(() => {
    const frame = requestAnimationFrame(() => setShown(probability));
    return () => cancelAnimationFrame(frame);
  }, [probability]);

  return (
    <figure className="gauge" role="img" aria-label={`${formatScore(probability)} estimated chance this text is AI-generated`}>
      <svg viewBox="0 0 240 134" aria-hidden="true">
        <defs>
          <linearGradient id="gauge-gradient" x1="0" x2="1" y1="0" y2="0">
            <stop offset="0" stopColor="var(--human)" />
            <stop offset="1" stopColor="var(--ai)" />
          </linearGradient>
        </defs>
        <path d={ARC} className="gauge-track" />
        <path d={ARC} className="gauge-fill" stroke="url(#gauge-gradient)" style={{ strokeDasharray: `${LENGTH * shown} ${LENGTH}` }} />
        <g className="gauge-knob-arm" style={{ transformOrigin: `${CX}px ${CY}px`, transform: `rotate(${shown * 180}deg)` }}>
          <circle cx={CX - R} cy={CY} r="10" className="gauge-knob" />
        </g>
      </svg>
      <div className="gauge-readout">
        <span className="gauge-value num">{formatScore(probability)}</span>
        <span className="gauge-caption">chance it's AI</span>
      </div>
      <div className="gauge-ends" aria-hidden="true">
        <span>Human</span>
        <span>AI</span>
      </div>
    </figure>
  );
}
