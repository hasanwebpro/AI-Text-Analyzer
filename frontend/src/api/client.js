/** Thin fetch wrapper. Every failure becomes an ApiError carrying an RFC 9457 problem object. */

export class ApiError extends Error {
  constructor(problem) {
    super(problem.detail || problem.title);
    this.name = "ApiError";
    this.problem = problem;
    this.status = problem.status;
  }
}

const NETWORK_PROBLEM = {
  status: 0,
  title: "Cannot reach the server",
  detail: "The analysis server did not answer. Start it with `python run.py` in the backend folder and try again.",
};

async function request(path, { method = "GET", body, form, signal } = {}) {
  let response;
  try {
    response = await fetch(path, {
      method,
      signal,
      // For a form the browser sets the multipart Content-Type (with its boundary) itself.
      headers: body ? { "Content-Type": "application/json" } : undefined,
      body: form ?? (body ? JSON.stringify(body) : undefined),
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new ApiError(NETWORK_PROBLEM);
  }

  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(payload ?? { status: response.status, title: "Request failed", detail: `The server answered ${response.status}.` });
  }
  return payload;
}

export const getModelReport = (signal) => request("/api/v1/model", { signal });

export const createAnalysis = (text, priorAi, signal) =>
  request("/api/v1/analyses", { method: "POST", body: priorAi == null ? { text } : { text, prior_ai: priorAi }, signal });

export const createBayesCalculation = (values, signal) =>
  request("/api/v1/bayes-calculations", { method: "POST", body: values, signal });

export const createPowerSimulation = (values, signal) => request("/api/v1/simulations/power", { method: "POST", body: values, signal });

export const createSamplingDistribution = (values, signal) =>
  request("/api/v1/simulations/sampling-distributions", { method: "POST", body: values, signal });

/** Upload a PDF or Word file; the server answers with the text it contains. */
export function createExtraction(file, signal) {
  const form = new FormData();
  form.append("file", file);
  return request("/api/v1/extractions", { method: "POST", form, signal });
}
