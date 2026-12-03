/** The sticky list of chapters; the one being read is highlighted. */

import { useActiveSection } from "../lib/useActiveSection.js";

const CHAPTERS = [
  { id: "data", label: "Data" },
  { id: "features", label: "Measures" },
  { id: "describe", label: "Compare" },
  { id: "test", label: "Tests" },
  { id: "probability", label: "Bayes" },
  { id: "model", label: "Models" },
  { id: "accuracy", label: "Accuracy" },
  { id: "limits", label: "Limits" },
];
const CHAPTER_IDS = CHAPTERS.map((c) => c.id);

export default function ChapterNav() {
  const active = useActiveSection(CHAPTER_IDS);
  return (
    <nav className="chapter-nav" aria-label="Chapters of the method">
      {CHAPTERS.map((c, i) => (
        <a key={c.id} href={`#${c.id}`} className={c.id === active ? "chapter-link chapter-link-on" : "chapter-link"} aria-current={c.id === active ? "true" : undefined}>
          <span className="num">{i + 1}</span>{c.label}
        </a>
      ))}
    </nav>
  );
}
