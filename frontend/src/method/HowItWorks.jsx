/**
 * "How it works": the statistics behind every number, in the order of the project's steps.
 * SOLID: Single Responsibility and Open/Closed. This file only arranges the chapters; each chapter is its own file,
 * and a new chapter is one new file plus one line here and in ChapterNav.
 */

import { useModel } from "../api/ModelContext.jsx";
import { Callout, Spinner } from "../components/ui.jsx";
import ChapterNav from "./ChapterNav.jsx";
import AccuracyChapter from "./chapters/AccuracyChapter.jsx";
import BayesChapter from "./chapters/BayesChapter.jsx";
import DataChapter from "./chapters/DataChapter.jsx";
import DescribeChapter from "./chapters/DescribeChapter.jsx";
import FeaturesChapter from "./chapters/FeaturesChapter.jsx";
import LimitsChapter from "./chapters/LimitsChapter.jsx";
import ModelChapter from "./chapters/ModelChapter.jsx";
import TestChapter from "./chapters/TestChapter.jsx";

export default function HowItWorks() {
  const { status, report, reload } = useModel();
  return (
    <section id="how-it-works" className="band" aria-labelledby="how-title">
      <div className="band-inner">
        <header className="band-head">
          <h2 id="how-title">How it works</h2>
          <p className="muted">Every number above comes from these steps, computed from the trained model, in the order of the project proposal.</p>
        </header>
        {status === "loading" ? <Spinner label="Loading the statistics" /> : null}
        {status === "error" ? (
          <Callout tone="error" title="Could not load the statistics">
            The server did not answer. <button type="button" className="link-btn" onClick={reload}>Try again</button>
          </Callout>
        ) : null}
        {status === "ready" ? (
          <>
            <ChapterNav />
            <div className="steps">
              <DataChapter report={report} />
              <FeaturesChapter report={report} />
              <DescribeChapter report={report} />
              <TestChapter report={report} />
              <BayesChapter report={report} />
              <ModelChapter report={report} />
              <AccuracyChapter report={report} />
              <LimitsChapter report={report} />
            </div>
          </>
        ) : null}
      </div>
    </section>
  );
}
