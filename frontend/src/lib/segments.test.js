import { describe, expect, it } from "vitest";
import { buildSegments } from "./segments.js";

describe("buildSegments", () => {
  const text = "First sentence here. Second one follows. Third closes it.";

  it("covers the whole text exactly, in order, with no gaps lost", () => {
    const passages = [
      { start: 0, end: 20, probability_ai: 0.9 },
      { start: 21, end: 57, probability_ai: 0.2 },
    ];
    const segments = buildSegments(text, passages);
    expect(segments.map((s) => s.text).join("")).toBe(text);
  });

  it("marks passage segments with their probability and the gaps with null", () => {
    const segments = buildSegments(text, [
      { start: 0, end: 20, probability_ai: 0.9 },
      { start: 21, end: 57, probability_ai: 0.2 },
    ]);
    expect(segments.map((s) => s.probability)).toEqual([0.9, null, 0.2]);
    expect(segments[1].text).toBe(" ");
  });

  it("numbers the passages from 1", () => {
    const segments = buildSegments(text, [{ start: 0, end: 20, probability_ai: 0.5 }, { start: 21, end: 57, probability_ai: 0.5 }]);
    expect(segments.filter((s) => s.index !== null).map((s) => s.index)).toEqual([1, 2]);
  });

  it("keeps leading and trailing text outside any passage as plain segments", () => {
    const segments = buildSegments("  hello world.  ", [{ start: 2, end: 14, probability_ai: 0.4 }]);
    expect(segments.map((s) => s.text)).toEqual(["  ", "hello world.", "  "]);
    expect(segments.map((s) => s.probability)).toEqual([null, 0.4, null]);
  });

  it("returns the whole text as one plain segment when there are no passages", () => {
    expect(buildSegments("abc", [])).toEqual([{ text: "abc", probability: null, index: null }]);
  });
});
