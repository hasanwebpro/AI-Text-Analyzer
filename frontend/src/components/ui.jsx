/**
 * Small building blocks used all over the page: message box, spinner, colour key, error boundary, fold-away section.
 *
 * SOLID (Single Responsibility): each is defined once here, so it looks and behaves the same everywhere.
 */
import { Component } from "react";

/** Message box. `error` announces itself to screen readers; the others are plain notes. */
export function Callout({ tone = "info", title, children }) {
  return (
    <div className={`callout callout-${tone}`} role={tone === "error" ? "alert" : "note"}>
      {title ? <strong className="callout-title">{title}</strong> : null}
      <div className="callout-body">{children}</div>
    </div>
  );
}

export function Spinner({ label = "Loading" }) {
  return (
    <span className="spinner" role="status">
      <span className="spinner-ring" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

/** A coloured dot or swatch whose shape also differs by group, so colour is never the only cue. */
export function GroupKey({ group }) {
  return (
    <span className={`group-key group-key-${group}`}>
      <span className="group-key-swatch" aria-hidden="true" />
      {group === "human" ? "Human texts" : "AI texts"}
    </span>
  );
}

/** If a screen crashes while drawing, shows a calm message instead of a blank page. */
export class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { failed: false };
  }

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidCatch(error) {
    console.error("Screen failed", error);
  }

  render() {
    if (!this.state.failed) return this.props.children;
    return (
      <div className="page">
        <Callout tone="error" title="This page could not be shown">
          Reload the page. If it keeps happening, open the browser console and send the error to the developer.
        </Callout>
      </div>
    );
  }
}

/** Detail that most readers can skip: collapsed by default, so each chapter leads with its headline and one visual. */
export function Disclosure({ summary, children }) {
  return (
    <details className="disclosure">
      <summary>{summary}</summary>
      <div className="disclosure-body">{children}</div>
    </details>
  );
}
