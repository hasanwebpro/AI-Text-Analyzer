/** Entry point: fonts, styles (design tokens first), press feedback, then the React app. */
import "@fontsource/roboto/400.css";
import "@fontsource/roboto/500.css";
import "@fontsource/roboto/700.css";
import "@fontsource/roboto-mono/400.css";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App.jsx";
import { installRipple } from "./lib/ripple.js";
import "./styles/tokens.css";
import "./styles/base.css";
import "./styles/material.css";  // components first, so layout and print rules can adjust them
import "./styles/layout.css";
import "./styles/viz.css";
import "./styles/motion.css";  // last: subtle shine and animation on top of everything

installRipple(); // MATERIAL: ripple on every button and top-bar link

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
