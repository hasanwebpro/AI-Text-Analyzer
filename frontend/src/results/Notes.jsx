/** Things to know about this result (the server's warnings). */

const OPEN_NOTES = new Set(["mixed_text", "not_english"]); // warnings the reader must see without asking

export default function Notes({ warnings }) {
  if (!warnings.length) return null;
  return (
    <details className="card notes" open={warnings.some((w) => OPEN_NOTES.has(w.code))}>
      <summary>
        Things to know about this result <span className="count">{warnings.length}</span>
      </summary>
      <ul>
        {warnings.map((w) => (
          <li key={w.code}>{w.message}</li>
        ))}
      </ul>
    </details>
  );
}
