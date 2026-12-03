/** Chapter 1 of "How it works". ML STEP 1 (data): sample sizes, the 80/20 split, and why texts are cut into passages. */

import { Callout, Disclosure, GroupKey } from "../../components/ui.jsx";
import { sourceLabel } from "../../lib/sources.js";
import { largestLengthGap } from "../../lib/takeaways.js";
import Chapter from "../Chapter.jsx";
import { lower } from "../helpers.js";

export default function DataChapter({ report }) {
  const { split, source, settings, length_confound: lc } = report;
  const c = source.cleaning;
  const kinds = Object.keys(split.by_source ?? {});
  const gap = largestLengthGap(lc);
  const several = kinds.length > 1;
  return (
    <Chapter
      id="data" number={1} title="The data"
      takeaway={`${c.rows_out.toLocaleString()} texts${several ? ` from ${kinds.length} kinds of writing` : ""}, split 80/20 before anything was learned. Every text is cut into passages of about ${settings.passage_words} words, so length cannot decide the answer.`}
    >
      <ul className="statrow">
        <li><strong className="num">{split.train_rows.toLocaleString()}</strong><span>study texts the model learned from</span></li>
        <li><strong className="num">{split.test_rows.toLocaleString()}</strong><span>unseen test texts, used once at the end</span></li>
        <li><strong className="num">{(split.train_passages ?? 0).toLocaleString()}</strong><span>passages measured in the study texts</span></li>
      </ul>
      <Callout tone="warn" title="Why passages and not whole texts">
        {gap.name ? `In ${lower(sourceLabel(gap.name))}, human` : "Human"} texts average {Math.round(gap.human)} words and AI texts {Math.round(gap.ai)}. Scored whole, a text could be recognised by its length alone.
        Scored in equal passages, only the writing counts.
      </Callout>
      <Disclosure summary="Show the numbers">
        {several ? (
          <div className="table-scroll">
            <table className="data">
              <thead><tr><th scope="col">Kind of writing</th><th scope="col" className="r">Study texts</th><th scope="col" className="r">Test texts</th></tr></thead>
              <tbody>
                {Object.entries(split.by_source).map(([name, n]) => (
                  <tr key={name}><th scope="row">{sourceLabel(name)}</th><td className="r num">{n.train.toLocaleString()}</td><td className="r num">{n.test.toLocaleString()}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : null}
        <div className="table-scroll">
          <table className="data">
            <thead><tr><th scope="col">Group</th><th scope="col" className="r">Study texts</th><th scope="col" className="r">Test texts</th><th scope="col" className="r">Test passages</th></tr></thead>
            <tbody>
              {["human", "ai"].map((g) => (
                <tr key={g}>
                  <th scope="row"><GroupKey group={g} /></th>
                  <td className="r num">{split.train_counts[g].toLocaleString()}</td>
                  <td className="r num">{split.test_counts[g].toLocaleString()}</td>
                  <td className="r num">{split.test_passages[g].toLocaleString()}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted">
          Source: {source.name}, {c.rows_in.toLocaleString()} rows. Removed {c.empty_removed} empty, {c.duplicates_removed} duplicate and {c.too_short_removed} texts under {settings.min_words} words.
          The split is random but repeatable (seed {settings.seed}) and keeps the mix of {several ? "kinds of writing and of " : ""}human and AI texts equal in both parts.
        </p>
      </Disclosure>
    </Chapter>
  );
}
