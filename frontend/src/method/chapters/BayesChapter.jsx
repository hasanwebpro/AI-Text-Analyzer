/** Chapter 5 of "How it works". STATS: Bayes' theorem on one measurement and on everyday words. */

import { Disclosure } from "../../components/ui.jsx";
import { formatNumber, formatPercent, oddsPhrase } from "../../lib/format.js";
import { largestEffect } from "../../lib/takeaways.js";
import Chapter from "../Chapter.jsx";
import { labelsOf, lower, meanDigits } from "../helpers.js";

const WORDS_SHOWN = 8;

function WordTable({ title, rows, side }) {
  return (
    <div>
      <h4>{title}</h4>
      <table className="data compact">
        <thead>
          <tr><th scope="col">Word</th><th scope="col" className="r">Human</th><th scope="col" className="r">AI</th><th scope="col" className="r">One use is</th></tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.word}>
              <th scope="row">{r.word}</th>
              <td className="r num">{formatNumber(r.human_per_10k, 1)}</td>
              <td className="r num">{formatNumber(r.ai_per_10k, 1)}</td>
              <td className={`r num evidence-${side}`}>{oddsPhrase(r.evidence)} {side === "ai" ? "AI" : "human"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function BayesChapter({ report }) {
  const labels = labelsOf(report.features);
  const top = largestEffect(report);
  const b = report.single_feature_bayes[top.name];
  const table = report.word_table;
  const words = table?.rows ?? [];
  const strongestAi = words[0];
  return (
    <Chapter
      id="probability" number={5} title="From evidence to probability"
      takeaway="Bayes' theorem turns “how common is this among AI passages?” into “how likely is AI, given this?”. Plain counting gives exactly the same answer."
    >
      {b.posterior !== null ? (
        <div className="equation" role="group" aria-label={`Bayes' theorem for ${lower(labels[top.name])}`}>
          <p className="equation-for">
            Take <strong>A</strong> = “the passage is AI” and <strong>F</strong> = “{lower(labels[top.name])} is above {formatNumber(b.cutoff, meanDigits(b.cutoff))}”.
          </p>
          <div className="equation-line num">
            <span className="eq-term"><small>P(F | A)</small>{formatNumber(b.p_f_given_a, 3)}</span>
            <span className="eq-op">×</span>
            <span className="eq-term"><small>P(A)</small>{formatNumber(b.prior_a, 3)}</span>
            <span className="eq-op">÷</span>
            <span className="eq-term"><small>P(F)</small>{formatNumber(b.p_f, 3)}</span>
            <span className="eq-op">=</span>
            <span className="eq-term eq-result"><small>P(A | F)</small>{formatNumber(b.posterior, 3)}</span>
          </div>
          <p className="muted">By counting (AI passages above the cut-off ÷ all passages above it): {formatNumber(b.direct_posterior, 3)}. Same number, two routes. Try your own numbers in “Play with the math” below.</p>
        </div>
      ) : null}

      {words.length ? (
        <>
          <h4 className="sub">The same idea, one word at a time</h4>
          <p className="chapter-why">
            In 1964 Mosteller and Wallace settled who wrote the disputed Federalist Papers by counting everyday words and applying Bayes' theorem. The “everyday-word evidence”
            measurement does the same: for each of {words.length} common words it compares how often AI texts and human texts use it.
            {strongestAi ? ` “${strongestAi.word}” appears ${formatNumber(strongestAi.ai_per_10k, 1)} times per 10,000 words in AI text but ${formatNumber(strongestAi.human_per_10k, 1)} in human text, so each use makes AI ${oddsPhrase(strongestAi.evidence)} more likely.` : ""}
          </p>
          <div className="wordtable">
            <WordTable title="Leans AI most" rows={words.slice(0, WORDS_SHOWN)} side="ai" />
            <WordTable title="Leans human most" rows={words.slice(-WORDS_SHOWN).reverse()} side="human" />
          </div>
          <p className="muted">
            Uses per 10,000 words in the study texts ({table.ai_total.toLocaleString()} AI words, {table.human_total.toLocaleString()} human words).
            Only words found in at least {formatPercent(table.min_share)} of the texts of {table.kinds_of_writing > 1 ? `every one of the ${table.kinds_of_writing} kinds of writing` : "the corpus"} are counted,
            so a topic word such as “patients” cannot give a text away.
          </p>
        </>
      ) : null}

      <Disclosure summary={`Bayes' theorem for all ${report.features.length} measurements`}>
        <div className="table-scroll">
          <table className="data compact">
            <thead>
              <tr><th scope="col">Measurement</th><th scope="col" className="r">Cut-off</th><th scope="col" className="r">P(F | A)</th><th scope="col" className="r">P(F | not A)</th><th scope="col" className="r">P(F)</th><th scope="col" className="r">P(A | F)</th><th scope="col" className="r">By counting</th></tr>
            </thead>
            <tbody>
              {report.features.map((f) => {
                const row = report.single_feature_bayes[f.name];
                if (row.posterior === null) return null;
                return (
                  <tr key={f.name}>
                    <th scope="row">{labels[f.name]}</th>
                    <td className="r num">{formatNumber(row.cutoff)}</td><td className="r num">{formatNumber(row.p_f_given_a, 3)}</td>
                    <td className="r num">{formatNumber(row.p_f_given_not_a, 3)}</td><td className="r num">{formatNumber(row.p_f, 3)}</td>
                    <td className="r num strong">{formatNumber(row.posterior, 3)}</td><td className="r num">{formatNumber(row.direct_posterior, 3)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p className="mono math-line">P(A | F) = P(F | A) × P(A) / P(F),  P(F) = P(F | A) P(A) + P(F | not A) P(not A)</p>
      </Disclosure>
      {words.length ? (
        <Disclosure summary="How the word probabilities are calculated">
          <p className="mono math-line">P(word | group) = (times the word appears in the group's texts + 1) / (all words in the group's texts + {words.length + 1})</p>
          <p className="mono math-line">evidence(word) = ln P(word | AI) − ln P(word | human)</p>
          <ul className="points">
            <li><strong>The “+ 1”.</strong> Add-one (Laplace) smoothing: a word never seen in one group gets a small probability instead of zero, so no single word can be infinite evidence.</li>
            <li><strong>The “+ {words.length + 1}”.</strong> One slot for each of the {words.length} words and one shared slot for any other word, so each group's probabilities add up to 1.</li>
            <li><strong>No peeking.</strong> While learning, a text is always measured with a table counted without that text and its neighbours (cross-fitting). Otherwise the table would already know the text's label.</li>
          </ul>
        </Disclosure>
      ) : null}
    </Chapter>
  );
}
