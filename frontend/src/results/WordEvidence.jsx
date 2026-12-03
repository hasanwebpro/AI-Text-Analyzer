import { oddsPhrase } from "../lib/format.js";

const quote = (word) => `“${word}”`;
const list = (words) => (words.length > 1 ? `${words.slice(0, -1).map(quote).join(", ")} and ${quote(words[words.length - 1])}` : quote(words[0]));

/** One sentence naming the everyday words that pulled hardest each way. */
export function wordHeadline(words) {
  const ai = words.ai.slice(0, 3).map((w) => w.word);
  const human = words.human.slice(0, 3).map((w) => w.word);
  if (!ai.length && !human.length) return "None of the everyday words in this text leaned clearly either way.";
  if (ai.length && human.length) return `${list(ai)} are more common in AI text; ${list(human)} in human text.`;
  return ai.length ? `${list(ai)} are more common in AI text. Nothing leaned human.` : `${list(human)} are more common in human text. Nothing leaned AI.`;
}

function WordColumn({ title, side, entries }) {
  return (
    <div className="words-col">
      <h4>{title}</h4>
      {entries.length ? (
        <ul className="word-chips">
          {entries.map((w) => (
            <li key={w.word} className={`word-chip word-chip-${side}`}>
              <span className="word-chip-word">{w.word}</span>
              <span className="word-chip-count num">×{w.count}</span>
              <span className="word-chip-odds num" title={`Each use is ${oddsPhrase(w.evidence)} more likely in ${side === "ai" ? "AI" : "human"} text`}>{oddsPhrase(w.evidence)}</span>
            </li>
          ))}
        </ul>
      ) : (
        <p className="muted">None in this text.</p>
      )}
    </div>
  );
}

/**
 * STATS: Bayes on everyday words: which common words in this text are used more by AI and which more by people.
 * The server names only words from the model's public table of everyday words, never the text itself.
 */
export default function WordEvidence({ words, tableSize }) {
  if (!words) return null;
  return (
    <section id="words" className="card" aria-labelledby="words-title">
      <div className="card-head">
        <div>
          <h3 id="words-title">Everyday words</h3>
          <p className="takeaway takeaway-sm">{wordHeadline(words)}</p>
        </div>
      </div>
      <div className="words">
        <WordColumn title="More typical of AI text" side="ai" entries={words.ai} />
        <WordColumn title="More typical of human text" side="human" entries={words.human} />
      </div>
      <p className="muted words-note">
        Each chip shows how often the word appears here and how much more likely one use is in that group's writing.{" "}
        {words.vocabulary_words.toLocaleString()} of this text's {words.total_words.toLocaleString()} words are in the table of{" "}
        {tableSize ? `${tableSize} ` : ""}everyday words; the rest count together as “any other word”. <a href="#probability">How word evidence works</a>
      </p>
    </section>
  );
}
