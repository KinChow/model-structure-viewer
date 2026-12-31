// Static layer-boundary guard: production code under structure/ must never
// depend on cost/ (eliminates structure <-> cost directory cycles), and
// shared/ must remain independent of both structure/ and cost/.
import assert from "node:assert/strict";
import test from "node:test";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const srcDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");
const structureDir = path.join(srcDir, "structure");
const costDir = path.join(srcDir, "cost");
const sharedDir = path.join(srcDir, "shared");

function listProductionJsFiles(dir) {
  if (!fs.existsSync(dir)) return [];
  const files = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (entry.name === "__tests__" || entry.name === "__fixtures__") continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      files.push(...listProductionJsFiles(full));
    } else if ((entry.name.endsWith(".js") || entry.name.endsWith(".jsx"))
      && !/\.test\.(js|jsx|mjs)$/.test(entry.name)) {
      files.push(full);
    }
  }
  return files;
}

function stripComments(source) {
  return source
    .replace(/\/\*[\s\S]*?\*\//g, "")
    .replace(/^\s*\/\/.*$/gm, "");
}

function extractImportSpecifiers(file) {
  const code = stripComments(fs.readFileSync(file, "utf8"));
  const specifiers = [];
  const patterns = [
    /\b(?:import|export)\b[^;"']*?\bfrom\s*["']([^"']+)["']/g,
    /\bimport\s*\(\s*["']([^"']+)["']\s*\)/g,
    /^\s*import\s+["']([^"']+)["']/gm,
  ];
  for (const pattern of patterns) {
    for (const match of code.matchAll(pattern)) {
      specifiers.push(match[1]);
    }
  }
  return specifiers;
}

function isInsideDir(targetPath, dir) {
  const rel = path.relative(dir, targetPath);
  return rel === "" || (!rel.startsWith("..") && !path.isAbsolute(rel));
}

function findForbiddenImports(rootDir, forbiddenDirs) {
  const violations = [];
  for (const file of listProductionJsFiles(rootDir)) {
    for (const specifier of extractImportSpecifiers(file)) {
      if (!specifier.startsWith(".")) continue;
      const resolved = path.resolve(path.dirname(file), specifier);
      if (forbiddenDirs.some((dir) => isInsideDir(resolved, dir))) {
        violations.push(`${path.relative(srcDir, file)} -> ${specifier}`);
      }
    }
  }
  return violations;
}

test("no production file under structure/ imports from cost/", () => {
  const violations = findForbiddenImports(structureDir, [costDir]);
  assert.deepEqual(
    violations,
    [],
    `Found forbidden structure -> cost imports:\n${violations.join("\n")}`,
  );
});

test("shared/ has no dependency on structure/ or cost/", () => {
  const violations = findForbiddenImports(sharedDir, [structureDir, costDir]);
  assert.deepEqual(
    violations,
    [],
    `Found forbidden shared -> structure/cost imports:\n${violations.join("\n")}`,
  );
});
