import { describe, expect, it } from "vitest";
import { formatNumber, formatPercent, formatPValue, formatScore, formatSigned, oddsPhrase } from "./format.js";

describe("formatScore", () => {
  it("shows a whole percent for the big headline number", () => {
    expect(formatScore(0.834)).toBe("83%");
    expect(formatScore(0.5)).toBe("50%");
  });
  it("never claims certainty", () => {
    expect(formatScore(0.9999)).toBe("> 99%");
    expect(formatScore(0.001)).toBe("< 1%");
  });
});

describe("formatPercent", () => {
  it("shows one decimal", () => expect(formatPercent(0.9523)).toBe("95.2%"));
  it("never claims certainty at the extremes", () => {
    expect(formatPercent(1)).toBe("> 99.9%");
    expect(formatPercent(0.99999)).toBe("> 99.9%");
    expect(formatPercent(0)).toBe("< 0.1%");
    expect(formatPercent(0.0004)).toBe("< 0.1%");
  });
});

describe("formatPValue", () => {
  it("reports tiny and underflowed p-values as an inequality", () => {
    expect(formatPValue(0)).toBe("< 0.0001");
    expect(formatPValue(6.8e-70)).toBe("< 0.0001");
  });
  it("keeps two significant digits otherwise", () => {
    expect(formatPValue(0.0321)).toBe("0.032");
    expect(formatPValue(0.5)).toBe("0.50");
  });
});

describe("formatNumber and formatSigned", () => {
  it("rounds to the requested digits", () => expect(formatNumber(3.14159, 2)).toBe("3.14"));
  it("returns a dash for missing values", () => expect(formatNumber(null)).toBe("–"));
  it("adds an explicit sign", () => {
    expect(formatSigned(1.234, 1)).toBe("+1.2");
    expect(formatSigned(-1.234, 1)).toBe("−1.2");
    expect(formatSigned(0, 1)).toBe("0.0");
  });
  it("never prints a signed zero: a value that rounds to nothing carries no sign", () => {
    expect(formatSigned(-0.04, 1)).toBe("0.0");
    expect(formatSigned(0.004, 2)).toBe("0.00");
    expect(formatSigned(-0.004, 2)).toBe("0.00");
    expect(formatSigned(-0.05, 1)).toBe("−0.1"); // but it keeps the sign once it rounds to something
  });
});

describe("oddsPhrase", () => {
  it("converts log-odds to a multiplier", () => expect(oddsPhrase(Math.log(3.2))).toBe("3.2×"));
  it("uses the magnitude for negative evidence", () => expect(oddsPhrase(-Math.log(2))).toBe("2.0×"));
  it("caps huge multipliers", () => expect(oddsPhrase(10)).toBe("> 100×"));
});
