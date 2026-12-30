function requireString(entry, key) {
  const value = entry[key];
  if (typeof value !== "string" || value.trim() === "") {
    throw new Error(`Catalog entry missing ${key}`);
  }
  return value;
}

export function normalizeCatalog(rawCatalog) {
  const models = Array.isArray(rawCatalog?.models) ? rawCatalog.models : [];
  return {
    models: models.map((entry) => ({
      modelId: requireString(entry, "model_id"),
      displayName: typeof entry.display_name === "string" && entry.display_name.trim() ? entry.display_name.trim() : null,
      releaseTime: typeof entry.release_time === "string" && entry.release_time.trim() ? entry.release_time.trim() : null,
      revision: entry.revision || null,
      structureMode: entry.structure_mode ?? "template",
      architecture: Array.isArray(entry.architectures) ? entry.architectures[0] : null,
      configPath: requireString(entry, "config_path"),
      modelType: entry.model_type || null,
      architectures: Array.isArray(entry.architectures) ? entry.architectures : [],
    })),
  };
}

export function staticAssetPath(relativePath, baseUrl = import.meta.env?.BASE_URL || "/") {
  const normalizedBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
  return `${normalizedBase}${relativePath.replace(/^\/+/, "")}`;
}

export function catalogPath(baseUrl) {
  return staticAssetPath("models/catalog.json", baseUrl);
}

export function modelConfigPath(entry, baseUrl) {
  return staticAssetPath(`models/${entry.configPath}`, baseUrl);
}

export function modelSidecarDir(entry) {
  return String(entry?.configPath || "").replace(/\\/g, "/").split("/").slice(0, -1).join("/");
}

export function headerTruthPath(entry, baseUrl) {
  return staticAssetPath(`models/${modelSidecarDir(entry)}/header-truth.json`, baseUrl);
}
