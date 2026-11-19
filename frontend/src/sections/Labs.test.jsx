import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "../api/client.js";
import Labs from "./Labs.jsx";

const edges = (n, lo, hi) => Array.from({ length: n + 1 }, (_, i) => lo + ((hi - lo) * i) / n);

vi.mock("../api/client.js", async (importOriginal) => ({
  ...(await importOriginal()),
  createBayesCalculation: vi.fn(),
  createSamplingDistribution: vi.fn(),
  createPowerSimulation: vi.fn(),
}));
const client = await import("../api/client.js");

beforeEach(() => {
  vi.clearAllMocks();
  client.createBayesCalculation.mockResolvedValue({ p_f_given_a: 0.7, p_f_given_not_a: 0.3, prior_a: 0.5, p_f: 0.5, posterior: 0.7 });
  client.createSamplingDistribution.mockResolvedValue({
    n: 25, trials: 1500, population_mean: 25, mean_of_means: 25.1, sd_of_means: 1.9, theoretical_se: 1.9, skewness_of_values: 2.1, skewness_of_means: 0.4,
    histogram: { edges: edges(25, 20, 30), counts: Array(25).fill(60) }, values_histogram: { edges: edges(25, 5, 80), counts: Array(25).fill(20) },
  });
  client.createPowerSimulation.mockResolvedValue({
    effect_size: 0.5, n_per_group: 30, alpha: 0.05, trials: 1500, empirical_power: 0.48, analytic_power: 0.47,
    p_value_histogram: { edges: edges(20, 0, 1), counts: Array(20).fill(75) },
  });
});

describe("Labs", () => {
  it("gives every lab a one-line takeaway, like the chapters of the method", () => {
    render(<Labs />);
    expect(screen.getByText(/strong signal can still mislead/)).toBeInTheDocument();
    expect(screen.getByText(/However skewed the raw values/)).toBeInTheDocument();
    expect(screen.getByText(/real difference can still go unnoticed/)).toBeInTheDocument();
  });

  it("reproduces the proposal's Bayes example once the answer arrives", async () => {
    render(<Labs />);
    expect(await screen.findByText("70.0%", {}, { timeout: 3000 })).toBeInTheDocument();
    expect(screen.getByText(/350 of the 500 texts that show F are AI/)).toBeInTheDocument();
  });

  it("shows the real-data sampling result next to the theory", async () => {
    render(<Labs />);
    expect(await screen.findByText("Skew of the raw values", {}, { timeout: 3000 })).toBeInTheDocument();
    expect(screen.getByText("Theory: σ / √n")).toBeInTheDocument();
  });

  it("states the power the simulation found", async () => {
    render(<Labs />);
    expect(await screen.findByText("48.0%", {}, { timeout: 3000 })).toBeInTheDocument();
    expect(screen.getByText(/Theory predicts 47.0%/)).toBeInTheDocument();
  });

  it("explains a failed calculation instead of leaving the lab empty", async () => {
    client.createBayesCalculation.mockRejectedValue(new ApiError({ status: 422, title: "Validation error", detail: "P(F) is 0, so P(A | F) is undefined." }));
    render(<Labs />);
    expect(await screen.findByText(/P\(F\) is 0/, {}, { timeout: 3000 })).toBeInTheDocument();
  });
});
