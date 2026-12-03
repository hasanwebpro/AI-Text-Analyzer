import { useCallback, useEffect, useRef, useState } from "react";
import { createAnalysis, createExtraction } from "../api/client.js";

export const MAX_UPLOAD_BYTES = 5_000_000;

const INITIAL = { phase: "input", text: "", source: null, fileMode: false, reading: false, result: null, analyzedText: "", error: null };

/**
 * The page is one flow: input -> processing -> results. This hook owns that flow so the screens stay simple.
 * Reading a file and scoring it is a single job for the user, so both happen under the processing screen.
 *
 * SOLID (Single Responsibility): all the "what happens next" logic is here, none of it in the screens.
 */
export function useAnalysisFlow() {
  const [state, setState] = useState(INITIAL);
  const controllerRef = useRef(null);

  const abort = useCallback(() => controllerRef.current?.abort(), []);
  useEffect(() => abort, [abort]);

  const begin = useCallback(() => {
    abort();
    controllerRef.current = new AbortController();
    return controllerRef.current;
  }, [abort]);

  const analyze = useCallback(
    async (text) => {
      const controller = begin();
      setState((s) => ({ ...s, phase: "processing", text, fileMode: false, reading: false, result: null, error: null }));
      try {
        const result = await createAnalysis(text, null, controller.signal);
        setState((s) => ({ ...s, result, analyzedText: text }));
      } catch (error) {
        if (error.name !== "AbortError") setState((s) => ({ ...s, error }));
      }
    },
    [begin],
  );

  const submitFile = useCallback(
    async (file) => {
      if (file.size > MAX_UPLOAD_BYTES) {
        const problem = { title: "File too large" };
        setState((s) => ({ ...s, error: { message: "That file is larger than 5 MB. Upload a smaller file or paste an excerpt.", problem } }));
        return;
      }
      const controller = begin();
      setState((s) => ({ ...s, phase: "processing", fileMode: true, reading: true, result: null, error: null, source: { name: file.name } }));
      try {
        const extracted = await createExtraction(file, controller.signal);
        setState((s) => ({ ...s, text: extracted.text, source: { name: file.name, kind: extracted.kind, pages: extracted.pages }, reading: false }));
        const result = await createAnalysis(extracted.text, null, controller.signal);
        setState((s) => ({ ...s, result, analyzedText: extracted.text }));
      } catch (error) {
        if (error.name !== "AbortError") setState((s) => ({ ...s, reading: false, error }));
      }
    },
    [begin],
  );

  return {
    state,
    analyze,
    submitFile,
    setText: (text) => setState((s) => ({ ...s, text, source: null, error: null })),
    showResults: () => setState((s) => ({ ...s, phase: "results" })),
    backToInput: () => {
      abort();
      setState((s) => ({ ...s, phase: "input", reading: false, error: null })); // keeps the text so it can be edited
    },
    startOver: () => {
      abort();
      setState(INITIAL);
    },
  };
}
