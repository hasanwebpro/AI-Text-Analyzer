/** The heading of the printed or saved PDF report (only visible on paper): what was analysed, when, by which model. */
export default function PrintHeader({ result }) {
  const trained = result.model.trained_at ? new Date(result.model.trained_at).toLocaleDateString() : "unknown date";
  return (
    <header className="print-only print-header">
      <h1>AI Text Analyzer report</h1>
      <p>
        Analysed on {new Date().toLocaleString()}. Model trained on {result.model.train_rows.toLocaleString()} texts ({result.model.source_name}) on {trained}.
      </p>
    </header>
  );
}
