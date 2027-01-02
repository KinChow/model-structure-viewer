#!/usr/bin/env node
// Release isolation check: ensures Model Explorer is completely absent from
// MSV production dependencies, Vite config, frontend source, and dist output.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const frontendDir = path.join(repoRoot, "frontend");
const violations = [];

const pkg = JSON.parse(fs.readFileSync(path.join(frontendDir, "package.json"), "utf8"));
for (const section of ["dependencies", "devDependencies", "optionalDependencies"]) {
  for (const dep of Object.keys(pkg[section] || {})) {
    if (dep.includes("model-explorer")) {
      violations.push(`frontend/package.json ${section} contains forbidden dependency: ${dep}`);
    }
  }
}

const viteCfg = fs.readFileSync(path.join(frontendDir, "vite.config.js"), "utf8");
if (/offlineExplorer|model-explorer|ai-edge-model-explorer/i.test(viteCfg)) {
  violations.push("frontend/vite.config.js still references Model Explorer or offlineExplorer");
}

function walkFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  const results = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) results.push(...walkFiles(full));
    else results.push(full);
  }
  return results;
}

for (const file of walkFiles(path.join(frontendDir, "src"))) {
  const rel = path.relative(repoRoot, file);
  if (/explorer/i.test(path.basename(file))) {
    violations.push(`Forbidden explorer source file in production tree: ${rel}`);
    continue;
  }
  const content = fs.readFileSync(file, "utf8");
  if (/ai-edge-model-explorer|model-explorer-visualizer|ExplorerPane|renderers\/explorer/i.test(content)) {
    violations.push(`Production source references Model Explorer: ${rel}`);
  }
}

for (const file of walkFiles(path.join(frontendDir, "public"))) {
  if (/model-explorer/i.test(path.basename(file))) {
    violations.push(`Forbidden Model Explorer asset in frontend/public: ${path.relative(repoRoot, file)}`);
  }
}

const distDir = path.join(frontendDir, "dist");
if (fs.existsSync(distDir)) {
  for (const file of walkFiles(distDir)) {
    const rel = path.relative(repoRoot, file);
    if (/model-explorer/i.test(path.basename(file))) {
      violations.push(`Forbidden Model Explorer artifact in dist: ${rel}`);
      continue;
    }
    if (/\.(js|mjs|html)$/i.test(file)) {
      const content = fs.readFileSync(file, "utf8");
      if (/ai-edge-model-explorer|model-explorer-visualizer|ExplorerPane/i.test(content)) {
        violations.push(`Built dist bundle references Model Explorer: ${rel}`);
      }
    }
  }
}

if (violations.length > 0) {
  console.error("Release isolation check FAILED:");
  for (const v of violations) console.error(`  - ${v}`);
  process.exit(1);
}

console.log("Release isolation check PASSED: 0 Model Explorer dependencies, sources, or dist assets.");
