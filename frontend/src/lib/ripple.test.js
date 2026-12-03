import { afterEach, describe, expect, it, vi } from "vitest";
import { installRipple } from "./ripple.js";

const press = (element, x = 30, y = 20) => element.dispatchEvent(new MouseEvent("pointerdown", { bubbles: true, clientX: x, clientY: y }));

describe("installRipple (Material press feedback)", () => {
  let remove = () => {};
  afterEach(() => {
    remove();
    document.body.innerHTML = "";
    vi.unstubAllGlobals();
  });

  it("starts a ripple inside the pressed button, centred on the pointer", () => {
    document.body.innerHTML = '<button class="btn-primary"><span>Analyze</span></button>';
    const button = document.querySelector("button");
    button.getBoundingClientRect = () => ({ left: 10, top: 10, width: 100, height: 40 });
    remove = installRipple();
    press(button.querySelector("span"), 40, 30);
    const ripple = button.querySelector(".ripple");
    expect(ripple).not.toBeNull();
    expect(ripple.getAttribute("aria-hidden")).toBe("true");
    expect(ripple.style.width).toBe("100px");
    expect(ripple.style.left).toBe("-20px"); // 40 - 10 - 100 / 2
    expect(ripple.style.top).toBe("-30px"); // 30 - 10 - 100 / 2
  });

  it("removes each ripple when its animation ends, so presses never pile up", () => {
    document.body.innerHTML = '<button class="link-btn">x</button>';
    remove = installRipple();
    press(document.querySelector("button"));
    document.querySelector(".ripple").dispatchEvent(new Event("animationend"));
    expect(document.querySelector(".ripple")).toBeNull();
  });

  it("does nothing for disabled buttons or other elements", () => {
    document.body.innerHTML = '<button class="btn-primary" disabled>x</button><p>text</p>';
    remove = installRipple();
    press(document.querySelector("button"));
    press(document.querySelector("p"));
    expect(document.querySelector(".ripple")).toBeNull();
  });

  it("respects the reduced-motion setting", () => {
    vi.stubGlobal("matchMedia", () => ({ matches: true }));
    document.body.innerHTML = '<button class="chip-btn">x</button>';
    remove = installRipple();
    press(document.querySelector("button"));
    expect(document.querySelector(".ripple")).toBeNull();
  });
});
