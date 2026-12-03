/** Chapter 8 of "How it works". Limits: what the numbers do not cover. */

import { formatPercent } from "../../lib/format.js";
import { sourceLabel } from "../../lib/sources.js";
import { generalisationGap } from "../../lib/takeaways.js";
import Chapter from "../Chapter.jsx";
import { lower } from "../helpers.js";

export default function LimitsChapter({ report }) {
  const gap = generalisationGap(report.evaluation);
  const kinds = Object.keys(report.split.by_source ?? {});
  return (
    <Chapter id="limits" number={8} title="Limits to state in the report" takeaway="A statistic is only as good as the data and the assumptions behind it.">
      <ul className="limits">
        <li>
          The model knows {kinds.length > 1 ? `${kinds.length} kinds of writing` : "one dataset"}: {kinds.map((k) => lower(sourceLabel(k))).join(", ")}.
          {gap ? ` On a kind it never studied, accuracy fell from ${formatPercent(gap.seen)} to ${formatPercent(gap.unseen)} on average.` : ""} Emails, chat messages and social posts are not covered and may be judged poorly.
        </li>
        <li>Only English is judged. Text the model cannot read (another language, a code listing, gibberish) is reported as “Can't tell” with a note, never given a verdict.</li>
        <li>The AI texts are answers, abstracts, essays, news articles and stories from a handful of systems (ChatGPT in 2022, five newer models in 2024). AI text written in the first person, or edited by a person afterwards, is likely to be missed.</li>
        <li>Language models change. The AI texts here were generated before the study; newer models write differently, so the rules learned can go out of date.</li>
        <li>Formal human writing (student essays, encyclopedia or textbook prose) is the most likely to be wrongly flagged, because it shares the measured habits of AI text.</li>
        <li>Passages from one text are related to each other, so the confidence range of a long text is narrower than it should be.</li>
        <li>The score is an estimate, never proof, and must not be used alone to accuse anyone.</li>
      </ul>
    </Chapter>
  );
}
