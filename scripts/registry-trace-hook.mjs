// Preload hook used by scripts/check-frontend-coverage.mjs to verify 100%
// execution of registered model builders and operator formula counts/fromNode keys.
// Imports FORMULAS standalone (without extractor.js) to also prove eager wiring.
import fs from "node:fs";
import path from "node:path";
import { MODELS } from "../frontend/src/structure/models/index.js";
import { FORMULAS } from "../frontend/src/structure/operators/formulas/index.js";

const traceDir = process.env.MSV_REGISTRY_TRACE_DIR;
if (traceDir) {
  const calls = {};
  const expectedModelKeys = Object.freeze(Object.keys(MODELS));
  const expectedFormulaKeys = Object.freeze(Object.keys(FORMULAS));

  const wrap = (obj, prop, tag) => {
    const original = obj[prop];
    if (typeof original !== "function") {
      throw new Error(`Registry trace hook expected callable ${tag}, got ${typeof original}`);
    }
    calls[tag] = 0;
    obj[prop] = new Proxy(original, {
      apply(fn, thisArg, args) {
        calls[tag] += 1;
        return Reflect.apply(fn, thisArg, args);
      },
    });
  };

  const wrapped = new Map();
  for (const key of expectedModelKeys) {
    const fn = MODELS[key];
    if (typeof fn !== "function") {
      throw new Error(`Registry trace hook expected callable MODELS.${key}, got ${typeof fn}`);
    }
    calls[`assemble:${key}`] = 0;
    if (!wrapped.has(fn)) {
      wrapped.set(fn, new Proxy(fn, {
        apply(target, thisArg, args) {
          const arch = args[0]?.architecture;
          if (arch && MODELS[arch] === wrapped.get(target)) {
            calls[`assemble:${arch}`] += 1;
          }
          return Reflect.apply(target, thisArg, args);
        },
      }));
    }
    MODELS[key] = wrapped.get(fn);
  }
  for (const id of expectedFormulaKeys) {
    const entry = FORMULAS[id];
    wrap(entry, "counts", `counts:${id}`);
    wrap(entry, "fromNode", `fromNode:${id}`);
  }
  process.on("exit", () => {
    try {
      fs.writeFileSync(
        path.join(traceDir, `${process.pid}-${Math.random().toString(36).slice(2, 8)}.json`),
        JSON.stringify(calls),
      );
    } catch {
      /* ignore write errors during abnormal termination */
    }
  });
}
