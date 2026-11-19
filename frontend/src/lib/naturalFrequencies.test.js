import { describe, expect, it } from "vitest";
import { naturalFrequencies } from "./naturalFrequencies.js";

describe("naturalFrequencies", () => {
  it("reproduces the proposal's worked example out of 1,000 texts", () => {
    const f = naturalFrequencies({ pA: 0.5, pFGivenA: 0.7, pFGivenNotA: 0.3 }, 1000);
    expect(f).toMatchObject({ ai: 500, human: 500, aiWithF: 350, aiWithoutF: 150, humanWithF: 150, humanWithoutF: 350, withF: 500 });
    expect(f.aiShareOfF).toBeCloseTo(0.7);
  });

  it("shows how a rare base rate drags the posterior down even for strong evidence", () => {
    const f = naturalFrequencies({ pA: 0.01, pFGivenA: 0.95, pFGivenNotA: 0.05 }, 10000);
    expect(f.ai).toBe(100);
    expect(f.aiWithF).toBeCloseTo(95);
    expect(f.humanWithF).toBeCloseTo(495);
    expect(f.aiShareOfF).toBeLessThan(0.2);
  });

  it("returns null for the share when F never happens", () => {
    expect(naturalFrequencies({ pA: 0.5, pFGivenA: 0, pFGivenNotA: 0 }, 1000).aiShareOfF).toBeNull();
  });

  it("always splits the total exactly", () => {
    const f = naturalFrequencies({ pA: 0.37, pFGivenA: 0.42, pFGivenNotA: 0.11 }, 1000);
    expect(f.ai + f.human).toBeCloseTo(1000);
    expect(f.aiWithF + f.aiWithoutF).toBeCloseTo(f.ai);
    expect(f.humanWithF + f.humanWithoutF).toBeCloseTo(f.human);
  });
});
