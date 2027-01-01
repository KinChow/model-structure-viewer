#!/usr/bin/env node
/**
 * Run frontend node:test suite with V8 LCOV coverage and enforce separate
 * line, branch, function, and file-presence gates across production src/*.js.
 * Works identically on Node 20 and Node 22 without relying on Node 22-only CLI flags.
 */
import { createRequire } from "node:module";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const frontendDir = path.join(repoRoot, "frontend");
const srcDir = path.join(frontendDir, "src");

const MIN_LINE = Number(process.env.MSV_MIN_JS_LINE ?? 95);
const MIN_BRANCH = Number(process.env.MSV_MIN_JS_BRANCH ?? 90);
const MIN_FUNC = Number(process.env.MSV_MIN_JS_FUNC ?? 95);

function listProductionJsFiles(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "__tests__" || entry.name === "__fixtures__") continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...listProductionJsFiles(full));
    } else if (entry.name.endsWith(".js") && !entry.name.endsWith(".test.js")) {
      out.push(path.relative(frontendDir, full).replace(/\\/g, "/"));
    }
  }
  return out.sort();
}

function parseLcov(text) {
  const records = new Map();
  let current = null;
  for (const line of text.split(/\r?\n/)) {
    if (line.startsWith("SF:")) {
      const rawPath = line.slice(3).trim();
      const rel = path.isAbsolute(rawPath)
        ? path.relative(frontendDir, rawPath).replace(/\\/g, "/")
        : rawPath.replace(/\\/g, "/");
      current = {
        file: rel,
        functions: [],
        nextFunction: 0,
        lf: 0,
        lh: 0,
        brf: 0,
        brh: 0,
        fnf: 0,
        fnh: 0,
      };
    } else if (current) {
      if (line.startsWith("FN:")) current.functions.push({ key: line.slice(3) });
      if (line.startsWith("FNDA:")) {
        const fn = current.functions[current.nextFunction++];
        const [count, name] = line.slice(5).split(",");
        if (fn?.key.endsWith("," + name)) fn.calls = Number(count);
      }
      if (line.startsWith("LF:")) current.lf = Number(line.slice(3)) || 0;
      else if (line.startsWith("LH:")) current.lh = Number(line.slice(3)) || 0;
      else if (line.startsWith("BRF:")) current.brf = Number(line.slice(4)) || 0;
      else if (line.startsWith("BRH:")) current.brh = Number(line.slice(4)) || 0;
      else if (line.startsWith("FNF:")) current.fnf = Number(line.slice(4)) || 0;
      else if (line.startsWith("FNH:")) current.fnh = Number(line.slice(4)) || 0;
      else if (line === "end_of_record") {
        records.set(current.file, current);
        current = null;
      }
    }
  }
  return records;
}

const registryTraceDir = fs.mkdtempSync(path.join(os.tmpdir(), "msv-registry-trace-"));
const registryHookPath = path.join(repoRoot, "scripts", "registry-trace-hook.mjs");

const run = spawnSync(
  process.execPath,
  [
    "--import",
    registryHookPath,
    "--test",
    "--experimental-test-coverage",
    "--test-reporter=lcov",
    "--test-reporter-destination=stdout",
    "--test-reporter=dot",
    "--test-reporter-destination=stderr",
  ],
  {
    cwd: frontendDir,
    env: { ...process.env, MSV_REGISTRY_TRACE_DIR: registryTraceDir },
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  },
);

if (run.stderr) process.stderr.write(run.stderr);
if (run.status !== 0) {
  fs.rmSync(registryTraceDir, { recursive: true, force: true });
  console.error(`\nFAIL: frontend tests exited with code ${run.status}`);
  process.exit(run.status ?? 1);
}

const productionFiles = listProductionJsFiles(srcDir);
const records = parseLcov(run.stdout || "");

let totalLF = 0;
let totalLH = 0;
let totalBRF = 0;
let totalBRH = 0;
let totalFNF = 0;
let totalFNH = 0;
const uncoveredFiles = [];

for (const file of productionFiles) {
  const rec = records.get(file);
  if (!rec) {
    uncoveredFiles.push(file);
    continue;
  }
  totalLF += rec.lf;
  totalLH += rec.lh;
  totalBRF += rec.brf;
  totalBRH += rec.brh;
  totalFNF += rec.fnf;
  totalFNH += rec.fnh;
}

const linePct = totalLF ? (100 * totalLH) / totalLF : 100;
const branchPct = totalBRF ? (100 * totalBRH) / totalBRF : 100;
const funcPct = totalFNF ? (100 * totalFNH) / totalFNF : 100;

console.log(`Frontend production JS files: ${productionFiles.length - uncoveredFiles.length}/${productionFiles.length} covered`);
console.log(`Frontend Lines:     ${totalLH}/${totalLF} (${linePct.toFixed(2)}%, gate >= ${MIN_LINE}%)`);
console.log(`Frontend Branches:  ${totalBRH}/${totalBRF} (${branchPct.toFixed(2)}%, gate >= ${MIN_BRANCH}%)`);
console.log(`Frontend Functions: ${totalFNH}/${totalFNF} (${funcPct.toFixed(2)}%, gate >= ${MIN_FUNC}%)`);

// Audit declarations by both name and location, not just file execution.
// A missing V8 record must fail the same way as an uncalled function.
const { parse } = createRequire(path.join(frontendDir, "package.json"))("@babel/parser");
let exported = 0;
const missed = [];
for (const file of productionFiles) {
  const source = fs.readFileSync(path.join(frontendDir, file), "utf8");
  const body = parse(source, { sourceType: "module" }).program.body;
  const hits = records.get(file)?.functions ?? [];
  for (const { type, declaration } of body) {
    if (type !== "ExportNamedDeclaration" || declaration?.type !== "FunctionDeclaration") continue;
    exported++;
    const key = declaration.loc.start.line + "," + declaration.id.name;
    if (!hits.some(fn => fn.key === key && fn.calls > 0)) missed.push(file + ":" + key);
  }
}
console.log(`JS exported function declarations: ${exported - missed.length}/${exported}`);
if (missed.length) console.error("Uncovered exports", missed);

// Verify 100% registry dispatch execution across MODELS, FORMULAS.counts, and FORMULAS.fromNode.
const registryTotals = {};
for (const file of fs.readdirSync(registryTraceDir).filter((f) => f.endsWith(".json"))) {
  const counts = JSON.parse(fs.readFileSync(path.join(registryTraceDir, file), "utf8"));
  for (const [k, v] of Object.entries(counts)) registryTotals[k] = (registryTotals[k] || 0) + v;
}
fs.rmSync(registryTraceDir, { recursive: true, force: true });
const registryMisses = [];
for (const [prefix, label] of [
  ["assemble:", "Model builders"],
  ["counts:", "Formula counts"],
  ["fromNode:", "Formula fromNode"],
]) {
  const entries = Object.entries(registryTotals).filter(([k]) => k.startsWith(prefix));
  const hit = entries.filter(([, v]) => v > 0);
  const miss = entries.filter(([, v]) => v === 0).map(([k]) => k.slice(prefix.length));
  console.log(`${label}: ${hit.length}/${entries.length}`);
  if (entries.length === 0 || miss.length > 0) {
    registryMisses.push(`${label}: missing [${miss.join(", ")}]`);
  }
}
if (registryMisses.length) console.error("Uncovered registry entries:", registryMisses);

let failed = exported === 0 || missed.length > 0 || registryMisses.length > 0;
if (uncoveredFiles.length > 0) {
  console.error(`FAIL: uncovered production JS files (${uncoveredFiles.length}):\n  ${uncoveredFiles.join("\n  ")}`);
  failed = true;
}
if (linePct < MIN_LINE) {
  console.error(`FAIL: line coverage ${linePct.toFixed(2)}% < ${MIN_LINE}%`);
  failed = true;
}
if (branchPct < MIN_BRANCH) {
  console.error(`FAIL: branch coverage ${branchPct.toFixed(2)}% < ${MIN_BRANCH}%`);
  failed = true;
}
if (funcPct < MIN_FUNC) {
  console.error(`FAIL: function coverage ${funcPct.toFixed(2)}% < ${MIN_FUNC}%`);
  failed = true;
}

process.exit(failed ? 1 : 0);
