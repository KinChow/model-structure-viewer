#!/usr/bin/env node
/**
 * Enforce frontend architecture boundaries (zero external npm dependencies so it
 * runs in pre-commit and clean CI environments without frontend/node_modules):
 * 1) Zero file-level circular dependencies across frontend/src production files
 *    (covering static imports, re-exports, dynamic import(), and Worker URLs).
 * 2) Zero top-level directory circular dependencies across domain layers.
 * 3) Forbidden cross-layer imports = 0 (e.g. structure -> model/cost/ui/root-util/app,
 *    shared -> any domain, pure cost core -> ui/i18n/api/model,
 *    structure/operators -> structure/layers).
 * 4) Pure offline graph build (buildStructure.js + modelArtifacts.js) has 0 external npm imports.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const defaultSrcDir = path.join(repoRoot, "frontend", "src");

function listProdFiles(dir, rootDir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "__tests__" || entry.name === "__fixtures__") continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...listProdFiles(full, rootDir));
    else if (/\.(js|jsx)$/.test(entry.name) && !/\.test\.(js|jsx)$/.test(entry.name)) {
      out.push(path.relative(rootDir, full).replace(/\\/g, "/"));
    }
  }
  return out.sort();
}

function resolveImport(srcDir, fromRel, spec) {
  if (!spec.startsWith(".")) return { external: spec };
  const base = path.resolve(srcDir, path.dirname(fromRel), spec);
  const candidates = [base, `${base}.js`, `${base}.jsx`, path.join(base, "index.js"), path.join(base, "index.jsx")];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) {
      const rel = path.relative(srcDir, candidate).replace(/\\/g, "/");
      if (!rel.startsWith("..") && /\.(js|jsx)$/.test(rel)) return { local: rel };
      return null;
    }
  }
  return null;
}

/** Strip line/block comments while preserving string literals so import regexes never match comments. */
function stripComments(code) {
  let out = "";
  let i = 0;
  const n = code.length;
  while (i < n) {
    const ch = code[i];
    const next = code[i + 1];
    if (ch === "'" || ch === "\"" || ch === "`") {
      const quote = ch;
      out += ch;
      i += 1;
      while (i < n) {
        const c = code[i];
        out += c;
        if (c === "\\" && i + 1 < n) {
          out += code[i + 1];
          i += 2;
          continue;
        }
        i += 1;
        if (c === quote) break;
      }
    } else if (ch === "/" && next === "/") {
      i += 2;
      while (i < n && code[i] !== "\n") i += 1;
    } else if (ch === "/" && next === "*") {
      i += 2;
      while (i < n && !(code[i] === "*" && code[i + 1] === "/")) i += 1;
      i += 2;
    } else {
      out += ch;
      i += 1;
    }
  }
  return out;
}

export function extractSpecs(code) {
  const cleaned = stripComments(code);
  const specs = new Set();
  const staticRe = /(?:^|[\n;])\s*(?:import|export)\s+(?:[^"'`]*?\s+from\s+)?["']([^"']+)["']/g;
  for (const match of cleaned.matchAll(staticRe)) {
    if (match[1]) specs.add(match[1]);
  }
  const dynamicRe = /\bimport\s*\(\s*["']([^"']+)["']\s*\)/g;
  for (const match of cleaned.matchAll(dynamicRe)) {
    if (match[1]) specs.add(match[1]);
  }
  const workerRe = /\bnew\s+URL\s*\(\s*["']([^"']+)["']\s*,\s*import\.meta\.url\s*\)/g;
  for (const match of cleaned.matchAll(workerRe)) {
    if (match[1]) specs.add(match[1]);
  }
  return [...specs];
}

function topDir(rel) {
  const slash = rel.indexOf("/");
  if (slash >= 0) return rel.slice(0, slash);
  if (rel === "main.jsx" || rel === "App.jsx") return "app";
  return "root-util";
}

function findCycles(adj) {
  const cycles = [];
  const state = new Map();
  const stack = [];
  function dfs(node) {
    state.set(node, 1);
    stack.push(node);
    for (const next of adj.get(node) || []) {
      if (state.get(next) === 1) {
        const idx = stack.indexOf(next);
        cycles.push([...stack.slice(idx), next]);
      } else if (!state.get(next)) {
        dfs(next);
      }
    }
    stack.pop();
    state.set(node, 2);
  }
  for (const node of [...adj.keys()].sort()) {
    if (!state.get(node)) dfs(node);
  }
  return cycles;
}

const FORBIDDEN_DIRS = {
  shared: new Set(["structure", "cost", "model", "api", "diagram", "components", "hooks", "i18n", "root-util", "app"]),
  structure: new Set(["model", "api", "cost", "diagram", "components", "hooks", "i18n", "root-util", "app"]),
  cost: new Set(["components", "hooks", "api", "model", "app"]),
};

export function scanArchitectureBoundaries(srcDir = defaultSrcDir, {
  offlineRoots = ["structure/buildStructure.js", "model/modelArtifacts.js"],
} = {}) {
  const files = listProdFiles(srcDir, srcDir);
  const fileAdj = new Map(files.map((f) => [f, new Set()]));
  const externalsByFile = new Map(files.map((f) => [f, new Set()]));
  const dirAdj = new Map();
  const forbidden = [];

  for (const file of files) {
    const source = fs.readFileSync(path.join(srcDir, file), "utf8");
    const fromDir = topDir(file);
    if (!dirAdj.has(fromDir)) dirAdj.set(fromDir, new Set());
    for (const spec of extractSpecs(source)) {
      const resolved = resolveImport(srcDir, file, spec);
      if (!resolved) continue;
      if (resolved.external) {
        externalsByFile.get(file).add(resolved.external);
        continue;
      }
      const target = resolved.local;
      fileAdj.get(file).add(target);
      const toDir = topDir(target);
      if (toDir !== fromDir) {
        dirAdj.get(fromDir).add(toDir);
        if (FORBIDDEN_DIRS[fromDir]?.has(toDir)) {
          forbidden.push(`${file} -> ${target} (${fromDir} -> ${toDir})`);
        }
        if (fromDir === "cost" && toDir === "i18n" && file !== "cost/ui.js") {
          forbidden.push(`${file} -> ${target} (pure cost core must not import i18n)`);
        }
      }
      // Deep sub-layer rule: structure/operators must never reverse-import structure/layers.
      if (file.startsWith("structure/operators/") && target.startsWith("structure/layers/")) {
        forbidden.push(`${file} -> ${target} (structure/operators -> structure/layers reverse dependency)`);
      }
    }
  }

  const fileCycles = findCycles(fileAdj);
  const dirCycles = findCycles(dirAdj);

  const offlineVisited = new Set();
  const offlineExternals = new Set();
  function walkOffline(file) {
    if (!fileAdj.has(file) || offlineVisited.has(file)) return;
    offlineVisited.add(file);
    for (const ext of externalsByFile.get(file) || []) {
      if (!ext.startsWith("node:")) offlineExternals.add(`${file} -> ${ext}`);
    }
    for (const dep of fileAdj.get(file) || []) walkOffline(dep);
  }
  for (const entry of offlineRoots) walkOffline(entry);

  return {
    files,
    fileCycles,
    dirCycles,
    forbidden,
    offlineExternals: [...offlineExternals],
    ok: fileCycles.length === 0 && dirCycles.length === 0 && forbidden.length === 0 && offlineExternals.size === 0,
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const result = scanArchitectureBoundaries();
  console.log(
    `Architecture scan: ${result.files.length} production files, `
    + `${result.fileCycles.length} file cycles, ${result.dirCycles.length} directory cycles, `
    + `${result.forbidden.length} forbidden edges, ${result.offlineExternals.length} offline npm deps`,
  );
  if (result.fileCycles.length > 0) console.error("FAIL: file cycles detected:", result.fileCycles);
  if (result.dirCycles.length > 0) console.error("FAIL: directory cycles detected:", result.dirCycles);
  if (result.forbidden.length > 0) console.error("FAIL: forbidden cross-layer imports:\n  " + result.forbidden.join("\n  "));
  if (result.offlineExternals.length > 0) {
    console.error("FAIL: offline graph build depends on external npm packages:\n  " + result.offlineExternals.join("\n  "));
  }
  process.exit(result.ok ? 0 : 1);
}
