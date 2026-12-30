import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const modelsRoot = path.join(repoRoot, "models");
const previousCatalogPath = path.join(modelsRoot, "catalog.json");

async function exists(filePath) {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
}

async function readJson(filePath) {
  return JSON.parse(await fs.readFile(filePath, "utf8"));
}

async function listDirectories(dirPath) {
  const entries = await fs.readdir(dirPath, { withFileTypes: true });
  return entries.filter((entry) => entry.isDirectory()).map((entry) => entry.name).sort();
}

const models = [];
let previousModels = [];
try {
  const previousCatalog = await readJson(previousCatalogPath);
  previousModels = Array.isArray(previousCatalog.models) ? previousCatalog.models : [];
} catch {
  previousModels = [];
}
const previousById = new Map(previousModels.map((entry) => [entry.model_id, entry]));
for (const org of await listDirectories(modelsRoot)) {
  for (const model of await listDirectories(path.join(modelsRoot, org))) {
    const modelDir = path.join(modelsRoot, org, model);
    const configPath = path.join(modelDir, "config.json");
    if (!(await exists(configPath))) continue;

    const config = await readJson(configPath);
    const previous = previousById.get(`${org}/${model}`) || {};
    if (!/^\d{4}-\d{2}-\d{2}T.*Z$/.test(previous.release_time || "")
      || !Number.isFinite(Date.parse(previous.release_time))) {
      throw new Error(`${org}/${model}: missing/invalid release_time; add a build-time metadata snapshot before generating the catalog`);
    }
    if (previous.revision && !/^[a-f0-9]{40}$/.test(previous.revision)) {
      throw new Error(`${org}/${model}: catalog revision must be a commit SHA`);
    }
    if (previous.structure_mode && previous.structure_mode !== "checkpoint-skeleton") {
      throw new Error(`${org}/${model}: invalid structure_mode`);
    }
    models.push({
      model_id: `${org}/${model}`,
      ...(previous.display_name ? { display_name: previous.display_name } : {}),
      release_time: previous.release_time,
      ...(previous.revision ? { revision: previous.revision } : {}),
      ...(previous.structure_mode ? { structure_mode: previous.structure_mode } : {}),
      config_path: `${org}/${model}/config.json`,
      model_type: config.model_type || null,
      architectures: Array.isArray(config.architectures) ? config.architectures : [],
    });
  }
}

await fs.writeFile(
  path.join(modelsRoot, "catalog.json"),
  `${JSON.stringify({ models }, null, 2)}\n`,
);
