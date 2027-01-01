// Run from the repository root with Node alone, before npm ci. Emit one graph per line.
import fs from "node:fs";
import path from "node:path";
import { buildStructureFromArtifacts } from "../../frontend/src/structure/buildStructure.js";
import { createModelArtifacts } from "../../frontend/src/model/modelArtifacts.js";

const catalog = JSON.parse(fs.readFileSync("models/catalog.json", "utf8")).models;
for (const entry of catalog) {
  const dir = path.dirname(path.join("models", entry.config_path));
  const config = JSON.parse(fs.readFileSync(path.join("models", entry.config_path), "utf8"));
  const readOpt = (name) => {
    const p = path.join(dir, name);
    return fs.existsSync(p) ? JSON.parse(fs.readFileSync(p, "utf8")) : null;
  };
  const truth = readOpt("skeleton-truth.json") || readOpt("header-truth.json");
  const sourceRef = readOpt("source-ref.json");
  const structure = buildStructureFromArtifacts(createModelArtifacts({
    config,
    modelId: entry.model_id,
    revision: entry.revision ?? null,
    checkpointTruth: truth,
    sourceRef,
  }));
  process.stdout.write(JSON.stringify([entry.model_id, structure.graph]) + "\n");
}
