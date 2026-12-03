import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import Header from "./Header.jsx";

const scrollTo = (y) => {
  Object.defineProperty(window, "scrollY", { value: y, configurable: true });
  fireEvent.scroll(window);
};

describe("Header (Material top app bar)", () => {
  afterEach(() => Object.defineProperty(window, "scrollY", { value: 0, configurable: true }));

  it("is flat at the top of the page and raised once the page is scrolled", () => {
    render(<Header phase="input" onNew={() => {}} />);
    const bar = screen.getByRole("banner");
    expect(bar).not.toHaveClass("topbar-scrolled");
    scrollTo(120);
    expect(bar).toHaveClass("topbar-scrolled");
    scrollTo(0);
    expect(bar).not.toHaveClass("topbar-scrolled");
  });

  it("starts raised when it appears on a page that is already scrolled", () => {
    Object.defineProperty(window, "scrollY", { value: 300, configurable: true });
    render(<Header phase="results" onNew={() => {}} />);
    expect(screen.getByRole("banner")).toHaveClass("topbar-scrolled");
  });
});
