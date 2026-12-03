/**
 * Shares the trained-model report (measurements, tests, accuracy) with every part of the page.
 *
 * SOLID (Dependency Inversion): components ask useModel() for the numbers; they never know how they are fetched.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { getModelReport } from "./client.js";

const ModelContext = createContext(null);

/** Loads the report once; everything below it reads the same copy. */
export function ModelProvider({ children }) {
  const [state, setState] = useState({ status: "loading", report: null, error: null });

  const load = useCallback((signal) => {
    setState({ status: "loading", report: null, error: null });
    getModelReport(signal)
      .then((report) => setState({ status: "ready", report, error: null }))
      .catch((error) => {
        if (error.name !== "AbortError") setState({ status: "error", report: null, error });
      });
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal);
    return () => controller.abort();
  }, [load]);

  const value = useMemo(() => ({ ...state, reload: () => load() }), [state, load]);
  return <ModelContext.Provider value={value}>{children}</ModelContext.Provider>;
}

export function useModel() {
  const value = useContext(ModelContext);
  if (!value) throw new Error("useModel must be used inside <ModelProvider>");
  return value;
}
