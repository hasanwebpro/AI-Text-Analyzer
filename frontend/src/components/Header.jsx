/** Two overlapping distributions: the whole project in one mark. */
function BrandMark() {
  return (
    <svg className="brand-mark" viewBox="0 0 32 32" aria-hidden="true">
      <circle cx="12" cy="16" r="9" fill="var(--human)" fillOpacity="0.85" />
      <circle cx="20" cy="16" r="9" fill="var(--ai)" fillOpacity="0.75" />
    </svg>
  );
}

/** On the results screen the header offers shortcuts down the page and a way back to a fresh start. */
export default function Header({ phase, onNew }) {
  return (
    <header className="topbar">
      <div className="topbar-inner">
        <button type="button" className="brand" onClick={onNew} aria-label="AI Text Analyzer, start over">
          <BrandMark />
          <span>AI Text Analyzer</span>
        </button>
        {phase === "results" ? (
          <nav aria-label="On this page" className="topnav">
            <a href="#highlights">Highlights</a>
            <a href="#how-it-works">Statistics</a>
            <a href="#accuracy">Accuracy</a>
            <a href="#labs">Math labs</a>
            <button type="button" className="btn-secondary btn-small" onClick={onNew}>New analysis</button>
          </nav>
        ) : null}
      </div>
    </header>
  );
}
