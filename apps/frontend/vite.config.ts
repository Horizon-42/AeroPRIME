import { defineConfig } from "vitest/config";   // vite's, typed with the `test` block below
import react from "@vitejs/plugin-react";
import cesium from "vite-plugin-cesium";
import { cpSync, existsSync, rmSync, symlinkSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { gzipPublicJson } from "./vitePlugins/gzipPublicJson";

const repoRoot = path.dirname(fileURLToPath(import.meta.url));

function preserveRuntimePublicAssets() {
  return {
    name: "aeroviz-preserve-runtime-public-assets",
    apply: "build" as const,
    closeBundle() {
      const distDir = path.join(repoRoot, "dist");
      const publicModelsDir = path.join(repoRoot, "public", "models");
      const distModelsDir = path.join(distDir, "models");
      // the two data links of `public/`: the static airport files and the stages' publications (`data_roots.py`)
      const links = ["data", "published"].map((name) => [path.join(repoRoot, "public", name), path.join(distDir, name)]);

      if (existsSync(publicModelsDir)) {
        rmSync(distModelsDir, { recursive: true, force: true });
        cpSync(publicModelsDir, distModelsDir, { recursive: true });
      }

      for (const [publicPath, distPath] of links) {
        rmSync(distPath, { recursive: true, force: true });
        if (existsSync(publicPath)) {
          symlinkSync(path.relative(distDir, publicPath), distPath, "dir");
        }
      }
    },
  };
}

// vite-plugin-cesium handles:
//   1. Copying Cesium's static assets (Workers, Assets, Widgets) to dist/
//   2. Setting CESIUM_BASE_URL so CesiumJS can find them at runtime
// You do NOT need to manually configure anything here for Cesium.
export default defineConfig({
  plugins: [
    react(),
    cesium(), // must come AFTER react()
    preserveRuntimePublicAssets(),
    gzipPublicJson(path.join(repoRoot, "public")),
  ],

  build: {
    // public/data and public/published are many GB and Vite would otherwise duplicate them into dist/.
    copyPublicDir: false,
  },

  server: {
    // Listen on every interface so the dev site is reachable from other
    // devices on the same network. The full-stack launcher can still override
    // this with --host when a narrower bind address is required.
    host: "0.0.0.0",
    watch: {
      // public/data is ~40k files (mostly local-terrain .f32 heightmap tiles), and
      // chokidar takes one inotify watch per file. Two dev servers at once exceeded
      // fs.inotify.max_user_watches (65536) and vite died on boot with ENOSPC.
      // Nothing under data/ is a build input — it's git-ignored generated output
      // fetched over HTTP at runtime — so watching it buys no HMR, only the crash.
      ignored: ["**/public/data/**", "**/public/published/**"],
    },
  },

  // ── Test configuration (Vitest) ──────────────────────────────────────────
  // Vitest reads this block when you run `npm test`.
  test: {
    environment: "jsdom", // simulate a browser DOM for React component tests
    globals: true,        // makes describe/it/expect available without imports
    setupFiles: ["./src/test-setup.ts"],
    coverage: {
      provider: "v8",
      reporter: ["text", "html"],
    },
  },
});
