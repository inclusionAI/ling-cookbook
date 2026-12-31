import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  root: path.join(__dirname, "web"),
  base: "./",
  build: {
    target: "es2022",
    outDir: path.join(__dirname, "ui-dist"),
    emptyOutDir: true,
    sourcemap: false,
  },
});
