import { useEffect, useState } from "react";

/** True once the page has moved down. The bar then rises above the content it covers. */
function useScrolled() {
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const update = () => setScrolled(window.scrollY > 0);
    update(); // the page may already be scrolled when this appears
    window.addEventListener("scroll", update, { passive: true });
    return () => window.removeEventListener("scroll", update);
  }, []);
  return scrolled;
}

/** Two overlapping distributions: the whole project in one mark. */
function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
      <circle cx="12" cy="16" r="9" fill="var(--human)" fillOpacity="0.85" />
      <circle cx="20" cy="16" r="9" fill="var(--ai)" fillOpacity="0.75" />
    </svg>
  );
}

/**
 * MATERIAL: the "top app bar". Flat at the top of the page, raised (shadow = elevation) once you scroll.
 * On the results screen it also offers a way back to a fresh start.
 */
export default function Header({ phase, onNew }) {
  const scrolled = useScrolled();
  return (
    <header className={scrolled ? "topbar topbar-scrolled" : "topbar"}>
      <div className="topbar-inner">
        <button type="button" className="brand" onClick={onNew} aria-label="AI Text Analyzer, start over">
          <BrandMark />
          <span>AI Text Analyzer</span>
        </button>
        {phase === "results" ? (
          <button type="button" className="btn-secondary btn-small" onClick={onNew}>New analysis</button>
        ) : null}
      </div>
    </header>
  );
}
