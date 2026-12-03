/**
 * Screen 1 of 3: paste a text or drop a PDF/Word file.
 *
 * SOLID (Single Responsibility): this screen only collects input. Reading files and scoring text happen elsewhere
 * (flow/useAnalysisFlow.js and the server), and it receives their handlers as props.
 * MATERIAL: outlined text field with label, one filled button for the main action, outlined button for upload,
 * chips for the examples.
 */
import { useRef, useState } from "react";
import { useModel } from "../api/ModelContext.jsx";
import { Callout } from "../components/ui.jsx";
import { EXAMPLES } from "../lib/examples.js";

const countWords = (text) => (text.trim() ? text.trim().split(/\s+/).length : 0);
const ACCEPT = ".pdf,.docx,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document";
const KIND_LABEL = { pdf: "PDF", docx: "Word" };

export default function InputScreen({ text, source, error, onTextChange, onSubmit, onFile }) {
  const { status, report } = useModel();
  const [dragging, setDragging] = useState(false);
  const fileInputRef = useRef(null);

  const minWords = report?.settings.min_words ?? 20;
  const words = countWords(text);
  const hint = words === 0 ? "" : words < minWords ? `${minWords - words} more words needed` : words < 50 ? "short texts give rougher scores" : "good length";

  function handleDrop(event) {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) onFile(file);
  }

  return (
    <section className="hero" aria-labelledby="hero-title">
      {/* MATERIAL: two panes on wide screens (message left, text field right); stacked on narrow ones. */}
      <div className="hero-copy">
        <h1 id="hero-title">
          Human or AI?
          <span className="hero-sub">See the math behind the answer.</span>
        </h1>
        <p className="hero-lead">Paste text or upload a PDF or Word file. You get the chance that AI wrote it, passage by passage.</p>
      </div>

      {/* MATERIAL: an "outlined text field". Its label sits on the border and turns blue while you type. */}
      <div className="composer-field">
        <label htmlFor="text-input" className="composer-label">Text to analyze</label>
        <form
          className={dragging ? "composer composer-drag" : "composer"}
          onSubmit={(e) => { e.preventDefault(); onSubmit(text); }}
          onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
          onDragLeave={() => setDragging(false)}
          onDrop={handleDrop}
          noValidate
        >
          {source?.kind ? (
            <div className="source-chip">
              <span className="source-kind">{KIND_LABEL[source.kind]}</span>
              <span className="source-name">{source.name}</span>
              {source.pages ? <span className="muted">{source.pages} {source.pages === 1 ? "page" : "pages"}</span> : null}
            </div>
          ) : null}
          <textarea
            id="text-input"
            value={text}
            onChange={(e) => onTextChange(e.target.value)}
            placeholder="Paste a paragraph or more, or drop a PDF or Word file here…"
            rows={9}
            maxLength={100000}
            aria-describedby="composer-meta"
          />
          <div className="composer-bar" id="composer-meta">
            <div className="composer-left">
              <input
                ref={fileInputRef}
                type="file"
                accept={ACCEPT}
                className="visually-hidden"
                tabIndex={-1}
                onChange={(e) => { const file = e.target.files?.[0]; e.target.value = ""; if (file) onFile(file); }}
              />
              <button type="button" className="btn-secondary" onClick={() => fileInputRef.current?.click()}>
                <svg viewBox="0 0 20 20" width="16" height="16" aria-hidden="true"><path d="M10 13V4m0 0L6.5 7.5M10 4l3.5 3.5M4 13v2.5A1.5 1.5 0 0 0 5.5 17h9a1.5 1.5 0 0 0 1.5-1.5V13" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" /></svg>
                Upload PDF or Word
              </button>
              <span className="composer-count">
                <strong className="num">{words}</strong> {words === 1 ? "word" : "words"}
                {hint ? <span className="muted"> · {hint}</span> : null}
              </span>
            </div>
            <button type="submit" className="btn-primary" disabled={!text.trim()}>Analyze</button>
          </div>
        </form>
      </div>
      <div className="examples">
        <span>No text at hand? Try</span>
        {EXAMPLES.map((example) => (
          <button key={example.key} type="button" className="chip-btn" onClick={() => onTextChange(example.text)}>{example.label}</button>
        ))}
      </div>

      {status === "error" ? (
        <Callout tone="error" title="The analysis server is not running">
          Start it with <code>run.bat</code> (or <code>python run.py</code> in the backend folder), then reload this page.
        </Callout>
      ) : null}
      {error ? <Callout tone="error" title={error.problem?.title ?? "Something went wrong"}>{error.message}</Callout> : null}
    </section>
  );
}
