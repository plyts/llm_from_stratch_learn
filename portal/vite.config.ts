// Compile le portail en UN script IIFE (pas de module ES) : il s'exécute aussi depuis file://, où
// les <script type="module"> sont refusés. Le résultat, guides/assets/portal.js, est commité puis
// intégré à guides/index.html par scripts/build_guides_data.py : l'élève n'a pas besoin de Node.
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const ASSETS = fileURLToPath(new URL("../guides/assets", import.meta.url));

export default defineConfig({
  plugins: [react()],
  publicDir: false,
  define: { "process.env.NODE_ENV": JSON.stringify("production") },
  build: {
    outDir: ASSETS,
    emptyOutDir: false, // guides/assets contient aussi style.css, app.js et les blocs chiffrés
    copyPublicDir: false,
    minify: true,
    sourcemap: false,
    reportCompressedSize: false,
    lib: {
      entry: fileURLToPath(new URL("src/main.tsx", import.meta.url)),
      formats: ["iife"],
      name: "LlmfsPortail",
      fileName: () => "portal.js",
    },
    rolldownOptions: {
      output: {
        postBanner: "/* Fichier généré depuis portal/ (npm run build) — ne pas éditer. */",
        comments: { legal: true }, // garde les avis de licence (MIT) de React dans le script
      },
    },
  },
  test: { environment: "node", include: ["test/**/*.test.ts"] },
});
