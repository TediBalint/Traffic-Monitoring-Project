import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";

// Everything goes into one HTML file, frontend/traffic-viewer.html, that opens without a server.
export default defineConfig({
  root: "src",
  plugins: [react(), viteSingleFile()],
  build: { outDir: "..", emptyOutDir: false, rollupOptions: { input: "src/traffic-viewer.html" } },
});
