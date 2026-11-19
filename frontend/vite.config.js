import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the React app runs on :5173 and forwards /api to the Flask server on :5000.
export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:5000" } },
  // Never inline assets as data: URIs; the server's Content-Security-Policy only allows same-origin files.
  build: { assetsInlineLimit: 0 },
  test: { environment: "jsdom", setupFiles: "./src/test/setup.js", css: false },
});
