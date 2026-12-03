/** SOLID: Single Responsibility. The frame every chapter shares; each chapter only provides its content. */

/** One chapter of the method: a headline you can read in a glance, one visual, and the detail tucked away. Numbered because the steps are a sequence. */
export default function Chapter({ id, number, title, takeaway, why, children }) {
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
