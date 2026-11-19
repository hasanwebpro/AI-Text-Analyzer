import { describe, expect, it } from "vitest";
import { binCenters, gaugePoint, linearScale, logOddsToProbability, niceTicks, smooth3, ledgerSteps } from "./chartMath.js";

describe("gaugePoint", () => {
  it("puts 0% on the left end, 50% at the top, 100% on the right end of the half circle", () => {
    const [lx, ly] = gaugePoint(0, 100, 100, 100);
    expect([Math.round(lx), Math.round(ly)]).toEqual([0, 100]);
    const [tx, ty] = gaugePoint(0.5, 100, 100, 100);
    expect([Math.round(tx), Math.round(ty)]).toEqual([100, 0]);
    const [rx, ry] = gaugePoint(1, 100, 100, 100);
    expect([Math.round(rx), Math.round(ry)]).toEqual([200, 100]);
  });
  it("clamps out-of-range probabilities", () => {
    expect(gaugePoint(2, 50, 50, 50)).toEqual(gaugePoint(1, 50, 50, 50));
  });
});

describe("smooth3", () => {
  it("averages each value with its neighbours", () => expect(smooth3([0, 4, 0])).toEqual([1, 2, 1]));
  it("keeps a flat series flat", () => expect(smooth3([2, 2, 2, 2])).toEqual([2, 2, 2, 2]));
  it("keeps the total area roughly unchanged", () => {
    const raw = [1, 3, 6, 3, 1];
    const sum = (a) => a.reduce((s, v) => s + v, 0);
    expect(sum(smooth3(raw))).toBeCloseTo(sum(raw), 5);
  });
});

describe("linearScale", () => {
  const s = linearScale([0, 10], [100, 200]);
  it("maps the domain to the range", () => {
    expect(s(0)).toBe(100);
    expect(s(5)).toBe(150);
    expect(s(10)).toBe(200);
  });
  it("clamps values outside the domain when asked", () => {
    expect(linearScale([0, 10], [0, 1], { clamp: true })(25)).toBe(1);
    expect(s(20)).toBe(300);
  });
  it("handles a zero-width domain without NaN", () => expect(Number.isFinite(linearScale([2, 2], [0, 1])(2))).toBe(true));
});

describe("binCenters", () => {
  it("returns the middle of each bin", () => expect(binCenters([0, 2, 4, 8])).toEqual([1, 3, 6]));
});

describe("logOddsToProbability", () => {
  it("is 0.5 at zero and symmetric", () => {
    expect(logOddsToProbability(0)).toBeCloseTo(0.5);
    expect(logOddsToProbability(2) + logOddsToProbability(-2)).toBeCloseTo(1);
  });
  it("does not overflow", () => {
    expect(logOddsToProbability(1000)).toBe(1);
    expect(logOddsToProbability(-1000)).toBe(0);
  });
});

describe("ledgerSteps", () => {
  const contributions = [
    { feature: "a", label: "A", evidence: 0.4 },
    { feature: "b", label: "B", evidence: -1.5 },
    { feature: "c", label: "C", evidence: 0.02 },
    { feature: "d", label: "D", evidence: 0.9 },
  ];

  it("starts at a typical passage, adds the evidence strongest first, and ends at the total", () => {
    const steps = ledgerSteps(-0.2, contributions);
    expect(steps.map((s) => s.kind)).toEqual(["start", "evidence", "evidence", "evidence", "evidence", "total"]);
    expect(steps.slice(1, 5).map((s) => s.feature)).toEqual(["b", "d", "a", "c"]);
    expect(steps[0]).toMatchObject({ start: 0, end: -0.2 });
    expect(steps[1]).toMatchObject({ start: -0.2, end: -1.7, direction: "human" });
    expect(steps[2].end).toBeCloseTo(-0.8);
    expect(steps[5].start).toBe(0);
    expect(steps[5].end).toBeCloseTo(-0.38);
  });

  it("folds the smaller measurements into one row so the total stays exact", () => {
    const steps = ledgerSteps(-0.2, contributions, 2);
    expect(steps.map((s) => s.kind)).toEqual(["start", "evidence", "evidence", "rest", "total"]);
    const rest = steps[3];
    expect(rest.count).toBe(2);
    expect(rest.end - rest.start).toBeCloseTo(0.42); // 0.4 + 0.02
    expect(rest.direction).toBe("ai");
    expect(steps[4].end).toBeCloseTo(-0.38); // the same total as when every row is shown
  });

  it("has no folded row when everything fits", () => {
    expect(ledgerSteps(0, contributions, 4).some((s) => s.kind === "rest")).toBe(false);
  });

  it("marks evidence close to zero as neutral", () => {
    expect(ledgerSteps(0, contributions).find((s) => s.feature === "c").direction).toBe("neutral");
  });
});

describe("niceTicks", () => {
  it("returns round tick values covering the range", () => {
    const t = niceTicks(-3.2, 7.4, 5);
    expect(t[0]).toBeLessThanOrEqual(-3.2);
    expect(t[t.length - 1]).toBeGreaterThanOrEqual(7.4);
    expect(t.every((v) => Number.isInteger(v))).toBe(true);
  });
});
