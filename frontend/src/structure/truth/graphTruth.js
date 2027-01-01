import { buildSkeleton } from "./skeleton.js";
import { canonicalModulePath } from "../../shared/modulePath.js";

export { canonicalModulePath };

function preparePathAliases(aliases = []) {
  return [...aliases]
    .sort((a, b) => String(b.from || "").length - String(a.from || "").length)
    .map((alias) => ({
      from: canonicalModulePath(alias?.from),
      to: canonicalModulePath(alias?.to),
    }))
    .filter(({ from, to }) => Boolean(from && to));
}

function applyPreparedPathAliases(path, preparedAliases) {
  for (const { from, to } of preparedAliases) {
    if (path === from) return to;
    if (path.startsWith(`${from}.`)) return `${to}${path.slice(from.length)}`;
  }
  return path;
}

function compareIndexedEntries(key) {
  return (a, b) => (a[key] < b[key] ? -1 : a[key] > b[key] ? 1 : a.index - b.index);
}

function lowerBound(entries, key, target) {
  let lo = 0;
  let hi = entries.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (entries[mid][key] < target) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

function queryPrefixEntries(sortedByAliased, prefix, used) {
  const matches = [];
  let i = lowerBound(sortedByAliased, "aliasedPath", prefix);
  while (i < sortedByAliased.length && sortedByAliased[i].aliasedPath === prefix) {
    const entry = sortedByAliased[i];
    if (!used.has(entry.node.id)) matches.push(entry);
    i += 1;
  }
  const dotStart = lowerBound(sortedByAliased, "aliasedPath", `${prefix}.`);
  const dotEnd = lowerBound(sortedByAliased, "aliasedPath", `${prefix}/`);
  for (let j = dotStart; j < dotEnd; j += 1) {
    const entry = sortedByAliased[j];
    if (!used.has(entry.node.id)) matches.push(entry);
  }
  if (matches.length > 1) matches.sort((a, b) => a.index - b.index);
  return matches.map((entry) => entry.node);
}

function markCanonicalDescendantsUsed(sortedByCanonical, candidatePath, used, usedTruthIds) {
  const start = lowerBound(sortedByCanonical, "canonicalPath", `${candidatePath}.`);
  const end = lowerBound(sortedByCanonical, "canonicalPath", `${candidatePath}/`);
  for (let i = start; i < end; i += 1) {
    const descendant = sortedByCanonical[i].node;
    used.add(descendant.id);
    usedTruthIds.push(descendant.canonical_id || descendant.id);
  }
}

/** Build a minimal Graph IR index from checkpoint skeleton facts. */
export function skeletonTruthGraph(skeleton) {
  const nodes = [];
  const edges = [];
  function visit(node, path, parentId = null, order = 0) {
    const expandedTruth = node.expanded_tensor_names?.length
      ? {
        expanded_params: node.expanded_params ?? 0,
        expanded_weight_shapes: node.expanded_weight_shapes || {},
        expanded_weight_dtypes: node.expanded_weight_dtypes || {},
        expanded_tensor_names: node.expanded_tensor_names,
      }
      : null;
    nodes.push({
      id: path,
      canonical_id: node.id,
      module_id: node.id,
      parent_id: parentId,
      order,
      name: node.name,
      type: node.type || "module",
      repeat: node.repeat ?? null,
      attributes: {
        ...(node.weight_dtypes && Object.keys(node.weight_dtypes).length ? { weight_dtypes: node.weight_dtypes } : {}),
        ...(expandedTruth ? { truth_expanded: expandedTruth } : {}),
      },
      source_fields: [],
      confidence: "high",
      params: node.params ?? null,
      weight_shapes: node.weight_shapes || null,
      dtype: node.dtype || null,
      input_shape: null,
      output_shape: null,
      value_source: "checkpoint",
      tensor_names: node.tensor_names || null,
    });
    const children = node.children || [];
    children.forEach((child, index) => visit(child, `${path}.${index}`, path, index));
    children.slice(0, -1).forEach((child, index) => edges.push({
      id: `${`${path}.${index}`}~${`${path}.${index + 1}`}`,
      source: `${path}.${index}`,
      target: `${path}.${index + 1}`,
      kind: "dataflow",
      evidence: "module-order",
      source_canonical_id: children[index].id,
      target_canonical_id: children[index + 1].id,
    }));
  }
  visit(skeleton, "root");
  return { version: 2, schema_version: 2, root_id: "root", nodes, edges };
}

/**
 * checkpoint 按模块路径绑到图节点。两端都剥 HF 根包装后做相等匹配。
 * 图 id 已是 HF `_modules` 名（layers / visual / vision_tower / language_model）。
 * 多候选记 ambiguous，不静默丢弃。
 */
export function bindTruthToGraph(graph, truthGraph, { truthPathAliases = [] } = {}) {
  const allTruthNodes = truthGraph?.nodes || [];
  const preparedAliases = preparePathAliases(truthPathAliases);
  // Precompute normalized and aliased paths once so aggregate-prefix and
  // descendant lookups use sorted binary-search ranges instead of O(N) scans.
  const indexedTruthNodes = allTruthNodes.map((node, index) => {
    const canonicalPath = canonicalModulePath(node.canonical_id || node.module_id || node.id);
    const aliasedPath = applyPreparedPathAliases(canonicalPath, preparedAliases);
    return { node, index, canonicalPath, aliasedPath };
  });
  const entryByNode = new Map(indexedTruthNodes.map((entry) => [entry.node, entry]));
  const sortedByAliased = [...indexedTruthNodes].sort(compareIndexedEntries("aliasedPath"));
  const sortedByCanonical = [...indexedTruthNodes].sort(compareIndexedEntries("canonicalPath"));
  const truthNodes = [];
  const truthByPath = new Map();
  for (const entry of indexedTruthNodes) {
    if (!(Number(entry.node.params) > 0)) continue;
    truthNodes.push(entry.node);
    if (entry.aliasedPath) {
      const pathEntries = truthByPath.get(entry.aliasedPath) || [];
      pathEntries.push(entry.node);
      truthByPath.set(entry.aliasedPath, pathEntries);
    }
  }
  const used = new Set();
  const boundIds = [];
  const usedTruthIds = [];
  const ambiguous = [];
  const nodes = (graph?.nodes || []).map((node) => {
    if (node.attributes?.checkpoint_module === false) return node;
    const templateId = node.canonical_id || node.module_id || node.id;
    const aggregatePrefix = node.attributes?.truth_path_prefix;
    if (aggregatePrefix) {
      const prefix = applyPreparedPathAliases(canonicalModulePath(aggregatePrefix), preparedAliases);
      const prefixCandidates = queryPrefixEntries(sortedByAliased, prefix, used);
      // A folded list node owns the complete repeated inventory. Its
      // representative descendants are retained for ordinary truth display,
      // but must not be counted a second time by an explicit aggregate bind.
      const expandedCandidates = prefixCandidates.filter((candidate) => candidate.attributes?.truth_expanded);
      const matches = expandedCandidates.length
        ? expandedCandidates
        : prefixCandidates.filter((candidate) => Number(candidate.params) > 0);
      if (matches.length > 0) {
        const tensorNames = matches.flatMap((candidate) =>
          candidate.attributes?.truth_expanded?.expanded_tensor_names || candidate.tensor_names || []);
        const weightShapes = {};
        const weightDtypes = {};
        let params = 0;
        for (const candidate of matches) {
          const expanded = candidate.attributes?.truth_expanded;
          params += expanded ? Number(expanded.expanded_params) || 0 : Number(candidate.params) || 0;
          const shapes = expanded ? expanded.expanded_weight_shapes : candidate.weight_shapes;
          const dtypes = expanded ? expanded.expanded_weight_dtypes : candidate.attributes?.weight_dtypes;
          for (const [name, shape] of Object.entries(shapes || {})) {
            const key = expanded ? name : `${candidate.canonical_id || candidate.id}.${name}`;
            weightShapes[key] = shape;
            if (dtypes?.[name]) {
              weightDtypes[key] = dtypes[name];
            }
          }
        }
        matches.forEach((candidate) => {
          used.add(candidate.id);
          const candidateCanonicalId = candidate.canonical_id || candidate.id;
          boundIds.push(candidateCanonicalId);
          usedTruthIds.push(candidateCanonicalId);
          // A folded list node owns its representative descendants as part
          // of the same checkpoint aggregate. Mark those layout-only truth
          // nodes consumed as well; otherwise appendGraphGaps would expose
          // the representative expert a second time.
          const candidatePath = entryByNode.get(candidate).canonicalPath;
          markCanonicalDescendantsUsed(sortedByCanonical, candidatePath, used, usedTruthIds);
        });
        return {
          ...node,
          params,
          weight_shapes: weightShapes,
          dtype: matches[0].dtype,
          tensor_names: tensorNames,
          value_source: "checkpoint",
          attributes: {
            ...(node.attributes || {}),
            ...(Object.keys(weightDtypes).length ? { weight_dtypes: weightDtypes } : {}),
            truth_aggregate_count: matches.length,
          },
        };
      }
    }
    const seen = new Set();
    const candidates = [];
    const templateKey = canonicalModulePath(templateId);
    if (templateKey) {
      for (const candidate of truthByPath.get(templateKey) || []) {
        if (used.has(candidate.id) || seen.has(candidate.id)) continue;
        seen.add(candidate.id);
        candidates.push(candidate);
      }
    }
    if (candidates.length > 1) {
      ambiguous.push({ template: templateId, candidates: candidates.map((candidate) => candidate.canonical_id || candidate.id) });
      return node;
    }
    const [truthNode] = candidates;
    if (!truthNode) return node;
    used.add(truthNode.id);
    const truthCanonicalId = truthNode.canonical_id || truthNode.id;
    boundIds.push(truthCanonicalId);
    usedTruthIds.push(truthCanonicalId);
    return {
      ...node,
      params: truthNode.params,
      weight_shapes: truthNode.weight_shapes,
      dtype: truthNode.dtype,
      tensor_names: truthNode.tensor_names,
      value_source: "checkpoint",
      attributes: {
        ...(node.attributes || {}),
        ...(truthNode.attributes?.weight_dtypes ? { weight_dtypes: truthNode.attributes.weight_dtypes } : {}),
      },
    };
  });
  return {
    graph: { ...graph, nodes },
    diagnostics: {
      graph_bound_modules: boundIds.length,
      graph_bound_tensors: new Set(nodes.flatMap(node =>
        node.value_source === "checkpoint" ? node.tensor_names || [] : [])).size,
      graph_truth_gaps: truthNodes.filter((node) => !used.has(node.id)).map((node) => node.canonical_id || node.id),
      graph_ambiguous_truth_matches: ambiguous,
      // appendGraphGaps walks the original skeleton, whose ids are canonical
      // module paths, not the temporary truth graph's layout ids (root.0...).
      graph_truth_used_ids: usedTruthIds,
    },
  };
}

function gapNodeDefinition(node, used) {
  const children = (node.children || []).map((child) => gapNodeDefinition(child, used)).filter(Boolean);
  const ownGap = Number(node.params) > 0 && !used.has(node.id);
  if (!ownGap && children.length === 0) return null;
  return {
    node,
    ownGap,
    children,
  };
}

function appendGapDefinition(definition, parentId, path, order, nodes, edges) {
  const node = definition.node;
  const graphNode = {
    id: path,
    canonical_id: node.id,
    module_id: node.id,
    parent_id: parentId,
    order,
    name: node.name,
    type: node.type || "module",
    repeat: node.repeat ?? null,
    attributes: {
      ...(node.weight_dtypes && Object.keys(node.weight_dtypes).length ? { weight_dtypes: node.weight_dtypes } : {}),
      execution_role: "diagnostic",
    },
    source_fields: [],
    confidence: "high",
    params: definition.ownGap ? node.params : 0,
    weight_shapes: definition.ownGap ? node.weight_shapes : null,
    dtype: definition.ownGap ? node.dtype : null,
    input_shape: null,
    output_shape: null,
    value_source: definition.ownGap ? "checkpoint" : null,
    tensor_names: definition.ownGap ? node.tensor_names : null,
  };
  nodes.push(graphNode);
  appendGapChildren(definition.children, path, nodes, edges);
  return graphNode;
}

function appendGapChildren(definitions, parentId, nodes, edges) {
  const children = definitions.map((child, index) =>
    appendGapDefinition(child, parentId, `${parentId}.${index}`, index, nodes, edges));
  for (let index = 0; index + 1 < children.length; index += 1) {
    const source = children[index];
    const target = children[index + 1];
    edges.push({
      id: `${source.id}~${target.id}`,
      source: source.id,
      target: target.id,
      source_canonical_id: source.canonical_id,
      target_canonical_id: target.canonical_id,
      kind: "dataflow",
      evidence: "module-order",
    });
  }
}

export function appendGraphGaps(graph, skeleton, usedTruthIds) {
  const used = new Set(usedTruthIds);
  const gapChildren = skeleton.params === 0 && skeleton.children?.length ? skeleton.children : [skeleton];
  const definitions = gapChildren.map((child) => gapNodeDefinition(child, used)).filter(Boolean);
  if (!definitions.length) return graph;
  const rootNodes = graph.nodes.filter((node) => node.parent_id === graph.root_id);
  const gapPath = `${graph.root_id}.${rootNodes.length}`;
  const gapContainer = {
    id: gapPath,
    canonical_id: "checkpoint_gaps",
    module_id: "checkpoint_gaps",
    parent_id: graph.root_id,
    order: rootNodes.length,
    name: "Checkpoint extra modules",
    type: "checkpoint-gaps",
    repeat: null,
    attributes: { class: "CheckpointExtraModules", execution_role: "diagnostic" },
    source_fields: [],
    confidence: "high",
    params: null,
    weight_shapes: null,
    dtype: null,
    input_shape: null,
    output_shape: null,
    value_source: null,
    tensor_names: null,
  };
  const nodes = [...graph.nodes, gapContainer];
  const edges = [...graph.edges];
  appendGapChildren(definitions, gapPath, nodes, edges);
  if (rootNodes.length) {
    const source = rootNodes[rootNodes.length - 1];
    edges.push({ id: `${source.id}~${gapPath}`, source: source.id, target: gapPath, source_canonical_id: source.canonical_id, target_canonical_id: gapContainer.canonical_id, kind: "dataflow", evidence: "module-order" });
  }
  return { ...graph, nodes, edges };
}

function describeCheckpointRoot(graph, name) {
  const node = graph.nodes.find((candidate) => candidate.id === graph.root_id);
  if (!node) return;
  Object.assign(node, {
    canonical_id: "skeleton",
    module_id: "skeleton",
    name: name || "Model",
    type: "model",
    attributes: { ...node.attributes, structure_scope: "checkpoint-skeleton" },
  });
}

export function enrichGraphWithTruth(graph, truth, {
  hasBuilder, modelName, architecture, truthPathAliases = [],
}) {
  const logicalParameterTotal = truth && "logicalParameterTotal" in truth
    ? truth.logicalParameterTotal
    : (truth?.parameterTotal ?? null);
  const storageParameterTotal = truth?.parameterTotal ?? null;
  const truthAggregatePaths = [...new Set((graph?.nodes || [])
    .map((node) => node.attributes?.truth_path_prefix)
    .filter(Boolean))];
  // 离线证据文件形态：truth.skeleton 是**已折叠**的 SkeletonNode（由
  // fetch-evidence --headers 从 safetensors 头部构建后入库，K3 原始张量
  // 表 59.7MB 折叠后小几个数量级，符合「仅轻量元数据入库」纪律）。
  // 在场时与 tensors 形态等价，压过 paramDtypes 推断层（聚合层已按
  // hasParameterCount 走 checkpoint 路径）。
  if (truth?.skeleton) {
    const truthGraph = skeletonTruthGraph(truth.skeleton);
    if (!hasBuilder) {
      describeCheckpointRoot(truthGraph, modelName || architecture);
      return {
        graph: truthGraph,
        diagnostics: {
          strategy: "skeleton-truth-file",
          total_tensors: truth.tensor_count ?? null,
          parameter_total: logicalParameterTotal,
          storage_parameter_total: storageParameterTotal !== logicalParameterTotal ? storageParameterTotal : null,
        },
      };
    }
    const bound = bindTruthToGraph(graph, truthGraph, { truthPathAliases });
    const enrichedGraph = appendGraphGaps(bound.graph, truth.skeleton, bound.diagnostics.graph_truth_used_ids);
    return {
      graph: enrichedGraph,
      diagnostics: {
        strategy: "template+truth-file",
        bound_modules: bound.diagnostics.graph_bound_modules,
      bound_tensors: bound.diagnostics.graph_bound_tensors,
        total_tensors: truth.tensor_count ?? null,
        parameter_total: logicalParameterTotal,
        storage_parameter_total: storageParameterTotal !== logicalParameterTotal ? storageParameterTotal : null,
        template_gaps: bound.diagnostics.graph_truth_gaps,
        ambiguous_truth_matches: bound.diagnostics.graph_ambiguous_truth_matches,
      },
    };
  }
  if (!truth || !Array.isArray(truth.tensors) || truth.tensors.length === 0) {
    if ((Number.isFinite(logicalParameterTotal) && logicalParameterTotal > 0)
      || (Number.isFinite(storageParameterTotal) && storageParameterTotal > 0)) {
      // S3：只有总量、没有逐张量。图仍是模板（或空网络），不改骨架。
      return {
        graph,
        diagnostics: {
          strategy: hasBuilder ? "template+header-truth" : "header-truth",
          total_tensors: truth.tensor_count ?? null,
          parameter_total: logicalParameterTotal,
          storage_parameter_total: storageParameterTotal !== logicalParameterTotal ? storageParameterTotal : null,
        },
      };
    }
    return { graph, diagnostics: { strategy: "no-truth" } };
  }
  const skeleton = buildSkeleton(truth.tensors, {
    preserveExpandedTruthPaths: truthAggregatePaths,
  });
  const truthGraph = skeletonTruthGraph(skeleton);
  if (!hasBuilder) {
    describeCheckpointRoot(truthGraph, modelName || architecture);
    return {
      graph: truthGraph,
      diagnostics: {
        strategy: "skeleton-truth",
        total_tensors: truth.tensors.length,
        parameter_total: logicalParameterTotal,
        storage_parameter_total: storageParameterTotal !== logicalParameterTotal ? storageParameterTotal : null,
      },
    };
  }
  const bound = bindTruthToGraph(graph, truthGraph, { truthPathAliases });
  const enrichedGraph = appendGraphGaps(bound.graph, skeleton, bound.diagnostics.graph_truth_used_ids);
  return {
    graph: enrichedGraph,
    diagnostics: {
      strategy: "template+truth",
      bound_modules: bound.diagnostics.graph_bound_modules,
      bound_tensors: bound.diagnostics.graph_bound_tensors,
      total_tensors: truth.tensors.length,
      parameter_total: logicalParameterTotal,
      storage_parameter_total: storageParameterTotal !== logicalParameterTotal ? storageParameterTotal : null,
      template_gaps: bound.diagnostics.graph_truth_gaps,
      ambiguous_truth_matches: bound.diagnostics.graph_ambiguous_truth_matches,
    },
  };
}
