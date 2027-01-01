// loopDecoder.js —— Loop Transformer 有限执行序列展开（GLM-5.4 等权重共享循环架构）。
//
// 物理层号 0..L-1 划分为三段：
//   - prelude:  [0 .. prelude-1]              （执行 1 轮，驻留权重）
//   - loop:     [prelude .. prelude+loop-1]   （执行 loop_cycles 轮；第 1 轮驻留权重，
//                                              后续轮次 weight_resident=false 共享物理权重、
//                                              复用第 1 轮 sparse KV 与 top-k 索引，并维护独立
//                                              local SWA 窗口）
//   - coda:     [prelude+loop .. L-1]         （执行 1 轮，驻留权重）
//
// 图保持严格无环（Graph Protocol v2 零协议变更），所有节点 canonical_id 全局唯一。
import { moduleSpec, withShapeDims } from "./base.js";
import { decoderLayerModule } from "./decoderLayer.js";
import { compactRanges, indexShareFoldSuffix, layerKinds, resolveLayerIndexSource } from "./ranges.js";
import { shapeFlow, tensorShapes } from "../operators/shapes.js";
import { tensorDims } from "../config/dims.js";
import {
  attentionKindOf,
  attentionScheduleOf,
  indexerScheduleOf,
  isIndexShareConfig,
} from "./schedule.js";
import { hfAttentionAttr, hfNamedClass } from "../archs/index.js";
import { foldedLayerName } from "./foldedLayerName.js";
import { operatorSpec, weightMatrixDecl } from "../operators/ops/index.js";

const MAX_LOOP_CYCLES = 64;
const MAX_EXECUTED_LAYERS = 4096;

function assertSafeNonNegativeInt(name, value) {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`loopDecoderNetwork: ${name} must be a non-negative safe integer, got ${value}`);
  }
}

function validateLoopGeometry(normalized) {
  const layers = normalized?.layers;
  if (!Number.isSafeInteger(layers) || layers <= 0) {
    throw new RangeError(`loopDecoderNetwork: layers must be a positive safe integer, got ${layers}`);
  }
  const preludeCount = normalized.loopPreludeLayers ?? 0;
  const loopCount = normalized.loopLayers ?? 0;
  const codaCount = normalized.loopCodaLayers ?? (layers - preludeCount - loopCount);
  const cycles = normalized.loopCycles ?? 1;
  assertSafeNonNegativeInt("loopPreludeLayers", preludeCount);
  assertSafeNonNegativeInt("loopLayers", loopCount);
  assertSafeNonNegativeInt("loopCodaLayers", codaCount);
  if (!Number.isSafeInteger(cycles) || cycles < 1 || cycles > MAX_LOOP_CYCLES) {
    throw new RangeError(`loopDecoderNetwork: loopCycles must be an integer in [1, ${MAX_LOOP_CYCLES}], got ${cycles}`);
  }
  if (preludeCount + loopCount + codaCount !== layers) {
    throw new RangeError(
      `loopDecoderNetwork: prelude(${preludeCount}) + loop(${loopCount}) + coda(${codaCount}) !== layers(${layers})`,
    );
  }
  const plannedExecutions = preludeCount + loopCount * cycles + codaCount;
  if (plannedExecutions > MAX_EXECUTED_LAYERS) {
    throw new RangeError(
      `loopDecoderNetwork: unrolled execution count ${plannedExecutions} exceeds limit ${MAX_EXECUTED_LAYERS}`,
    );
  }
  return { layers, preludeCount, loopCount, codaCount, cycles };
}

function loopRegionGateSpec(id, label, normalized, cycleIndex) {
  const shapes = tensorShapes(normalized);
  const dims = tensorDims(normalized);
  const hidden = normalized.hiddenSize || 0;
  return operatorSpec(id, label, "loop_region_gate", {
    ...shapeFlow(shapes.hidden, shapes.hidden),
    bias: true,
    semantic_role: "loop_region_gate",
    loop_cycle: cycleIndex,
    formula: "x_{k+1} = x_k + sigmoid(W x_k + b) * (z_k - x_k)",
    weightMatrices: [
      weightMatrixDecl("replicated", { shape: [1, hidden], quantizable: false }),
      weightMatrixDecl("replicated", { shape: [1], quantizable: false }),
    ],
    implementation: ["vLLM.GlmLoopModel.loop_region_gate"],
  }, { input: dims.hidden, output: dims.hidden });
}

export function loopDecoderNetwork(id, normalized) {
  const shapes = tensorShapes(normalized);
  const dims = tensorDims(normalized);
  const { layers, preludeCount, loopCount, codaCount, cycles } = validateLoopGeometry(normalized);
  const defaultLayerKind = normalized.experts ? "moe" : "dense";
  const defaultAttentionKind = attentionKindOf(normalized);
  const kinds = layerKinds(normalized, defaultLayerKind);
  const attentionSchedule = attentionScheduleOf(normalized);
  const attentionKinds = attentionSchedule?.length
    ? attentionSchedule
    : Array.from({ length: layers }, () => defaultAttentionKind);
  const indexerSchedule = indexerScheduleOf(normalized);
  const indexShare = isIndexShareConfig(normalized);
  const attnAttr = hfAttentionAttr(normalized, "qsa");
  const indexerId = (physIndex) => `${id}.${physIndex}.${attnAttr}.indexer`;

  const combinedKinds = kinds.map((kind, index) => {
    const attentionKind = attentionKinds[index] || defaultAttentionKind;
    return `${kind}:${attentionKind}${indexShareFoldSuffix(attentionKind, index, indexerSchedule, indexShare)}`;
  });

  const children = [];
  const crossEdges = [];
  const crossRelations = [];
  let executionCursor = 0;

  function emitSegment({ start, end, segment, loopCycle = 0, idPrefix = id }) {
    if (end < start) return [];
    const windowKinds = combinedKinds.slice(start, end + 1);
    const segmentChildren = [];
    for (const range of compactRanges(windowKinds)) {
      const gStart = range.start + start;
      const gEnd = range.end + start;
      const repeat = gEnd - gStart + 1;
      const execStart = executionCursor;
      const execEnd = executionCursor + repeat - 1;
      executionCursor += repeat;
      const [layerKind, attentionKind] = String(range.kind).split(":");
      const nodeId = `${idPrefix}.${gStart}`;
      const weightSourcePrefix = loopCycle > 0 ? `${id}.${gStart}` : null;
      const layer = decoderLayerModule(nodeId, normalized, {
        layerKind,
        attentionKind,
        layerIndex: gStart,
        loopCycle,
        weightSourcePrefix,
        executionIndex: execStart,
        indexerSchedule,
      });
      const labelBase = loopCycle > 0 ? `DecoderLayer (Cycle ${loopCycle + 1})` : "DecoderLayer";
      layer.name = foldedLayerName(gStart, gEnd, labelBase);
      layer.type = "layer-group";
      layer.repeat = repeat;

      const indexSource = resolveLayerIndexSource(normalized, gStart, {
        indexerSchedule,
        indexShare,
        loopCycle,
      });

      layer.attributes = {
        ...layer.attributes,
        range: `${gStart}..${gEnd}`,
        physical_range: `${gStart}..${gEnd}`,
        execution_range: `${execStart}..${execEnd}`,
        loop_segment: segment,
        loop_cycle: loopCycle,
        weight_resident: loopCycle === 0,
        ...(loopCycle > 0 ? {
          checkpoint_module: false,
          weight_source_path: `${id}.${gStart}`,
          kv_source_layer: gStart,
        } : {}),
        ...(indexSource != null ? {
          index_source_layer: indexSource,
          index_source_layer_id: indexerId(indexSource),
        } : {}),
      };
      segmentChildren.push(layer);
      if (indexSource != null) {
        const from = indexerId(indexSource);
        const to = `${nodeId}.${attnAttr}.index_reuse`;
        crossEdges.push([from, to]);
        crossRelations.push({
          from,
          to,
          relation: "index-reuse",
          label: loopCycle > 0
            ? `reuse cycle-1 top-k from layer ${indexSource}`
            : `reuse top-k from layer ${indexSource}`,
        });
      }
      if (loopCycle > 0) {
        const kvFrom = `${id}.${gStart}.${attnAttr}.sparse_attention`;
        const kvTo = `${nodeId}.${attnAttr}.sparse_attention`;
        crossEdges.push([kvFrom, kvTo]);
        crossRelations.push({
          from: kvFrom,
          to: kvTo,
          relation: "kv-reuse",
          label: `reuse cycle-1 sparse KV from layer ${gStart}`,
        });
      }
    }
    children.push(...segmentChildren);
    return segmentChildren;
  }

  // 1. Prelude: physical layers [0 .. preludeCount - 1]
  emitSegment({ start: 0, end: preludeCount - 1, segment: "prelude", loopCycle: 0 });

  // 2. Looped middle region: physical layers [preludeCount .. preludeCount + loopCount - 1] × cycles
  const loopStart = preludeCount;
  const loopEnd = preludeCount + loopCount - 1;
  for (let cycle = 0; cycle < cycles; cycle += 1) {
    // GLM-5.4 places two region gates (loop_region_gate_1_0 before cycle 1,
    // loop_region_gate_1_1 before cycle 2) to damp state transitions across passes.
    children.push(loopRegionGateSpec(
      `loop_region_gate_1_${cycle}`,
      `Loop Region Gate (Cycle ${cycle + 1})`,
      normalized,
      cycle,
    ));
    emitSegment({
      start: loopStart,
      end: loopEnd,
      segment: "loop",
      loopCycle: cycle,
      idPrefix: cycle === 0 ? id : `${id}_cycle${cycle}`,
    });
  }

  // 3. Coda: physical layers [preludeCount + loopCount .. layers - 1]
  const codaStart = preludeCount + loopCount;
  emitSegment({ start: codaStart, end: codaStart + codaCount - 1, segment: "coda", loopCycle: 0 });

  const sequenceEdges = children.slice(0, -1).map((child, index) => [child.id, children[index + 1].id]);
  const totalExecutions = executionCursor;
  return withShapeDims(moduleSpec(
    id,
    "Loop Decoder Layers",
    "decoder",
    {
      class: hfNamedClass(normalized, "modelClass", "Model"),
      num_hidden_layers: layers,
      unique_physical_layers: layers,
      executed_layers: totalExecutions,
      loop_prelude_layers: preludeCount,
      loop_layers: loopCount,
      loop_coda_layers: codaCount,
      loop_cycles: cycles,
      loop_swa_window: normalized.loopSwaWindow,
      sequence: true,
      dataflow_edges: [...sequenceEdges, ...crossEdges],
      ...(crossRelations.length ? { dataflow_edge_relations: crossRelations } : {}),
      ...shapeFlow(shapes.hidden, shapes.hidden),
    },
    children,
    totalExecutions || undefined,
  ), dims.hidden, dims.hidden);
}
