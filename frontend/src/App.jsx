import { ModelProvider, useModel } from "./api/ModelContext.jsx";
import Header from "./components/Header.jsx";
import InputScreen from "./components/InputScreen.jsx";
import ProcessingScreen from "./components/ProcessingScreen.jsx";
import ResultsScreen from "./components/ResultsScreen.jsx";
import { ErrorBoundary } from "./components/ui.jsx";
import { useAnalysisFlow } from "./flow/useAnalysisFlow.js";

/** One page, three screens that swap in place: input, processing, results. `stageMs` and `finishMs` set the pace of the progress screen. */
function Flow({ stageMs, finishMs }) {
  const flow = useAnalysisFlow();
  const { report } = useModel();
  const { state } = flow;

  return (
    <>
      <Header phase={state.phase} onNew={flow.startOver} />
      <main id="main">
        <ErrorBoundary>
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
      <footer className="footer">
        <p>Built for the Probability and Statistics course. Scores are estimates, never proof, and should not be used on their own to accuse anyone of using AI.</p>
        <p className="credits">
          Training data: <a href="https://huggingface.co/datasets/Hello-SimpleAI/HC3" target="_blank" rel="noreferrer">HC3</a> (Guo et al., 2023, CC BY-SA 4.0), which also supplies the two example texts; the{" "}
          <a href="https://www.kaggle.com/datasets/hasanyiitakbulut/ai-and-human-text-dataset" target="_blank" rel="noreferrer">Kaggle AI and Human Text Dataset</a> (CC BY 4.0); and{" "}
          <a href="https://huggingface.co/datasets/artnitolog/llm-generated-texts" target="_blank" rel="noreferrer">llm-generated-texts</a> (no license stated; human essays, news and stories paired with newer AI models).
        </p>
      </footer>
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
