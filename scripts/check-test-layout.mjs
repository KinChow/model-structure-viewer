#!/usr/bin/env node
/**
 * Enforce unified frontend test layout:
 * All unit tests (*.test.js / *.test.jsx) under frontend/src MUST live inside
 * a `__tests__/` directory (no mixed colocated root/sibling test files).
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const srcDir = path.join(repoRoot, "frontend", "src");

function walk(dir) {
  const out = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) out.push(...walk(full));
    else if (/\.test\.(js|jsx)$/.test(entry.name)) {
      out.push(path.relative(repoRoot, full).replace(/\\/g, "/"));
    }
  }
  return out.sort();
}

const tests = walk(srcDir);
const misplaced = tests.filter((rel) => !rel.includes("/__tests__/"));
if (misplaced.length > 0) {
  console.error(`FAIL: ${misplaced.length} frontend test file(s) outside __tests__/:\n  ${misplaced.join("\n  ")}`);
  process.exit(1);
}
console.log(`Test layout check: ${tests.length}/${tests.length} frontend unit tests unified under __tests__/ (0 misplaced)`);
