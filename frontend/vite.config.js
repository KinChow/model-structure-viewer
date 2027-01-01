import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const modelsRoot = path.join(repoRoot, "models");

function contentType(filePath) {
  if (filePath.endsWith(".json")) return "application/json; charset=utf-8";
  if (filePath.endsWith(".md")) return "text/markdown; charset=utf-8";
  if (filePath.endsWith(".py")) return "text/x-python; charset=utf-8";
  return "application/octet-stream";
}

function isFrontendModelAsset(filePath) {
  const name = path.basename(filePath);
  return name === "catalog.json" || name === "config.json" || name === "source-ref.json" || name === "skeleton-truth.json" || name === "header-truth.json";
}

export { isFrontendModelAsset };

export function isPathInside(root, candidate) {
  const relative = path.relative(root, candidate);
  return relative !== ""
    && relative !== ".."
    && !relative.startsWith(`..${path.sep}`)
    && !path.isAbsolute(relative);
}

function modelsStaticPlugin() {
  return {
    name: "models-static-assets",
    configureServer(server) {
      server.middlewares.use("/models", (req, res, next) => {
        const requestPath = decodeURIComponent((req.url || "").split("?")[0]).replace(/^\/+/, "");
        const filePath = path.resolve(modelsRoot, requestPath);
        if (!isPathInside(modelsRoot, filePath)) {
          res.statusCode = 403;
          res.end("Forbidden");
          return;
        }
        if (!isFrontendModelAsset(filePath)) {
          next();
          return;
        }
        if (!fs.existsSync(filePath) || !fs.statSync(filePath).isFile()) {
          next();
          return;
        }
        res.setHeader("Content-Type", contentType(filePath));
        fs.createReadStream(filePath).pipe(res);
      });
    },
    closeBundle() {
      const target = path.join(__dirname, "dist", "models");
      fs.rmSync(target, { recursive: true, force: true });
      fs.cpSync(modelsRoot, target, {
        recursive: true,
        filter: (source) => fs.statSync(source).isDirectory() || isFrontendModelAsset(source),
      });
    },
  };
}

// Static deployment has no Model Explorer extension service. Keep this
// version-checked change local to the emitted asset, never mutate node_modules.
function offlineExplorer() {
  const fileName = "model-explorer-0.2.0.js";
  const original = fs.readFileSync(path.join(__dirname,
    "node_modules/ai-edge-model-explorer-visualizer/dist/main_browser.js"), "utf8");
  const probe = "yield this.getExtensionsForExternal()";
  if (original.split(probe).length !== 2) throw new Error("Review Model Explorer offline extension discovery");
  const source = "// MSV offline build: extension discovery disabled.\n" + original.replace(probe, "[]");
  return {
    name: "offline-model-explorer",
    configureServer(server) {
      server.middlewares.use("/" + fileName, (_req, res) => {
        res.setHeader("Content-Type", "text/javascript");
        res.end(source);
      });
    },
    generateBundle() {
      this.emitFile({ type: "asset", fileName, source });
    },
  };
}

export default defineConfig({
  // 相对 base：静态部署（GitHub Pages 子路径等）下资源可解析
  base: "./",
  plugins: [react(), modelsStaticPlugin(), offlineExplorer()],
  // The worker is first imported after a model opens. Prebundle its
  // dependency with the app so discovery cannot reload the canvas.
  optimizeDeps: { include: ["elkjs/lib/elk-worker.min.js"] },
  build: {
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (id.includes("node_modules")) {
            if (id.includes("katex")) return "vendor-katex";
            if (id.includes("@xyflow")) return "vendor-xyflow";
            if (id.includes("react-dom") || id.includes("/react/")) return "vendor-react";
            if (id.includes("@huggingface/hub") || id.includes("intl-messageformat")) return "vendor-runtime";
            return undefined;
          }
          if (id.includes("/src/structure/operators/formulas/")) return "formulas-engine";
          if (id.includes("/src/structure/models/") || id.includes("/src/structure/layers/") || id.includes("/src/structure/operators/ops/")) return "structure-builders";
          return undefined;
        },
      },
    },
  },
});
