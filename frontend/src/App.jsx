/**
 * The app shell: one page, three screens that swap in place (input -> processing -> results).
 *
 * SOLID (Single Responsibility): this file only chooses which screen to show. The steps and their state live in
 * flow/useAnalysisFlow.js, and each screen lives in screens/.
 * SOLID (Dependency Inversion): screens receive data and handlers as props; none of them calls the server itself.
 */
import { ModelProvider, useModel } from "./api/ModelContext.jsx";
import Header from "./components/Header.jsx";
import InputScreen from "./screens/InputScreen.jsx";
import ProcessingScreen from "./screens/ProcessingScreen.jsx";
import ResultsScreen from "./screens/ResultsScreen.jsx";
import { ErrorBoundary } from "./components/ui.jsx";
import { useAnalysisFlow } from "./flow/useAnalysisFlow.js";

/** `stageMs` and `finishMs` set the pace of the progress screen (tests pass 0). */
function Flow({ stageMs, finishMs }) {
  const flow = useAnalysisFlow();
  const { report } = useModel();
  const { state } = flow;

  return (
    <>
      <Header phase={state.phase} onNew={flow.startOver} />
      <main id="main">
        <ErrorBoundary>
          {/* MATERIAL: "fade through". A new key redraws the box, so each new screen fades in. */}
          <div key={state.phase} className="screen">
            {state.phase === "input" ? (
              <InputScreen text={state.text} source={state.source} error={state.error} onTextChange={flow.setText} onSubmit={flow.analyze} onFile={flow.submitFile} />
            ) : null}
            {state.phase === "processing" ? (
              <ProcessingScreen
                fileMode={state.fileMode}
                reading={state.reading}
                ready={state.result !== null}
                error={state.error}
                summary={state.result ? { words: state.result.word_count, passages: state.result.passages.length, timings: state.result.timings_ms } : null}
                onDone={flow.showResults}
                onBack={flow.backToInput}
                onCancel={flow.backToInput}
                stageMs={stageMs}
                finishMs={finishMs}
                featureCount={report?.features?.length}
                passageWords={report?.settings?.passage_words}
              />
            ) : null}
            {state.phase === "results" && state.result ? <ResultsScreen result={state.result} analyzedText={state.analyzedText} /> : null}
          </div>
        </ErrorBoundary>
      </main>
      {/* The data licences ask for credit; it sits under the results so the landing page stays clean. */}
      {state.phase === "results" ? (
        <footer className="footer">
          <p className="credits">
            Training data: <a href="https://huggingface.co/datasets/Hello-SimpleAI/HC3" target="_blank" rel="noreferrer">HC3</a> (Guo et al., 2023, CC BY-SA 4.0), which also supplies the two example texts; the{" "}
            <a href="https://www.kaggle.com/datasets/hasanyiitakbulut/ai-and-human-text-dataset" target="_blank" rel="noreferrer">Kaggle AI and Human Text Dataset</a> (CC BY 4.0); and{" "}
            <a href="https://huggingface.co/datasets/artnitolog/llm-generated-texts" target="_blank" rel="noreferrer">llm-generated-texts</a> (no license stated; human essays, news and stories paired with newer AI models).
          </p>
        </footer>
      ) : null}
    </>
  );
}

export default function App({ stageMs = 600, finishMs = 1100 }) {
  return (
    <ModelProvider>
      <a className="skip-link" href="#main">Skip to content</a>
      <Flow stageMs={stageMs} finishMs={finishMs} />
    </ModelProvider>
  );
}
