import { act, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import ProcessingScreen from "./ProcessingScreen.jsx";

const summary = { words: 366, passages: 7, timings: { passages: 0.4, features: 26.2, evidence: 4.1, calibration: 0.1, total: 31.3 } };
const base = { fileMode: false, reading: false, ready: false, error: null, summary: null, onDone: () => {}, onBack: () => {}, onCancel: () => {} };

// Each stage schedules the next one only after React has committed, so time is advanced one tick at a time.
const tick = (times, ms) => {
  for (let i = 0; i < times; i += 1) act(() => vi.advanceTimersByTime(ms));
};

describe("ProcessingScreen", () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  it("walks through the stages in order, one at a time", () => {
    render(<ProcessingScreen {...base} stageMs={500} />);
    expect(screen.getByRole("heading", { name: "Cutting the text into passages" })).toBeInTheDocument();
    expect(screen.getByText("Step 1 of 5")).toBeInTheDocument();
    tick(1, 500);
    expect(screen.getByRole("heading", { name: "Measuring 18 things" })).toBeInTheDocument();
    tick(2, 500);
    expect(screen.getByRole("heading", { name: "Weighing the evidence" })).toBeInTheDocument();
  });

  it("waits on the last stage until the result has really arrived", () => {
    render(<ProcessingScreen {...base} ready={false} stageMs={500} />);
    tick(20, 500); // ten seconds
    expect(screen.getByRole("heading", { name: "Calibrating the probability" })).toBeInTheDocument();
    expect(screen.getByText(/Taking longer than usual/)).toBeInTheDocument(); // the slow state after 8 seconds
  });

  it("finishes with the real timings from the server, then hands over to the results", () => {
    const onDone = vi.fn();
    const { rerender } = render(<ProcessingScreen {...base} stageMs={100} finishMs={400} onDone={onDone} />);
    tick(6, 100); // reaches the last stage and waits there
    rerender(<ProcessingScreen {...base} ready summary={summary} stageMs={100} finishMs={400} onDone={onDone} />);
    tick(2, 100);
    expect(screen.getByRole("heading", { name: "Analysis finished" })).toBeInTheDocument();
    expect(screen.getByText(/366 words in 7 passages, scored in 31 ms/)).toBeInTheDocument();
    expect(screen.getByText("26 ms")).toBeInTheDocument(); // measuring
    expect(screen.getAllByText("< 1 ms")).toHaveLength(2); // cutting passages and calibrating each take under a millisecond
    expect(onDone).not.toHaveBeenCalled();
    tick(5, 100);
    expect(onDone).toHaveBeenCalledTimes(1);
  });

  it("holds on the file-reading stage until the file has really been read", () => {
    const { rerender } = render(<ProcessingScreen {...base} fileMode reading stageMs={100} />);
    tick(10, 500);
    expect(screen.getByRole("heading", { name: "Reading your file" })).toBeInTheDocument();
    expect(screen.getByText("Step 1 of 6")).toBeInTheDocument();
    rerender(<ProcessingScreen {...base} fileMode reading={false} stageMs={100} />);
    tick(1, 100);
    expect(screen.getByRole("heading", { name: "Cutting the text into passages" })).toBeInTheDocument();
  });

  it("shows what went wrong, and offers a way back", async () => {
    vi.useRealTimers();
    const onBack = vi.fn();
    const error = { message: "The text has 3 words; at least 20 are needed.", problem: { title: "Text too short" } };
    render(<ProcessingScreen {...base} error={error} onBack={onBack} />);
    expect(screen.getByRole("heading", { name: "Text too short" })).toBeInTheDocument();
    expect(screen.getByText("Stopped")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Back to your text" }));
    expect(onBack).toHaveBeenCalled();
  });

  it("does not offer Cancel once it has finished or failed", () => {
    render(<ProcessingScreen {...base} error={{ message: "x", problem: { title: "t" } }} />);
    expect(screen.queryByRole("button", { name: "Cancel" })).not.toBeInTheDocument();
  });
});
