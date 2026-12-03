/**
 * MATERIAL: the "ripple". A soft circle grows from the exact point you press, so you can see the press was received.
 *
 * SOLID (Open/Closed): one listener on the whole page. A new button gets the effect just by using one of these classes;
 * no component has to change.
 */
const PRESSABLE = ".btn-primary, .btn-secondary, .btn-tonal, .chip-btn, .link-btn, .brand, .passage-row";

function addRipple(event) {
  // Accessibility: people who ask their system for less motion get no ripple.
  if (window.matchMedia?.("(prefers-reduced-motion: reduce)").matches) return;
  const target = event.target.closest?.(PRESSABLE);
  if (!target || target.disabled) return;

  const box = target.getBoundingClientRect();
  const size = Math.max(box.width, box.height); // big enough to cover the whole button as it grows
  const ripple = document.createElement("span");
  ripple.className = "ripple";
  ripple.setAttribute("aria-hidden", "true"); // decoration only: screen readers must not announce it
  ripple.style.width = ripple.style.height = `${size}px`;
  ripple.style.left = `${event.clientX - box.left - size / 2}px`;
  ripple.style.top = `${event.clientY - box.top - size / 2}px`;
  ripple.addEventListener("animationend", () => ripple.remove());
  target.append(ripple);
}

/** Starts listening and returns a function that stops (used by tests and for clean-up). */
export function installRipple() {
  document.addEventListener("pointerdown", addRipple);
  return () => document.removeEventListener("pointerdown", addRipple);
}
