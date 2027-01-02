import { stagePeakVramBytes } from "../../cost/parallel.js";
import { formatBytes } from "../../formatters.js";
import { t } from "../../i18n/format.js";

function heaviestProjectedStage(projected) {
  if (!projected?.ok || !Array.isArray(projected.stages) || projected.stages.length === 0) return null;
  let best = null;
  let bestPeak = -Infinity;
  for (const stage of projected.stages) {
    const peak = stagePeakVramBytes(stage);
    if (peak == null) return null;
    if (peak > bestPeak) {
      bestPeak = peak;
      best = stage;
    }
  }
  return best ? { stage: best, peakBytes: bestPeak } : null;
}

/**
 * VRAM stacked bar, main/draft/shared rollup, memory breakdown, and KV ownership strip.
 * Single-card capacity marker and over-capacity highlight bind exclusively to the
 * active stage's heaviest card (never comparing aggregate multi-card VRAM to 1 card).
 */
export default function CostVramCard({
  cost,
  accounting,
  available,
  projected,
  language,
  english,
  memoryBreakdownRows,
  kvOwners,
}) {
  const draftWeight = accounting?.draft.weightBytes || 0;
  const draftKvBytes = cost?.memory.draftKvBytes || 0;
  const peak = heaviestProjectedStage(projected);
  const perCardMode = peak != null;
  const barWeights = perCardMode
    ? (peak.stage.weightWorstBytes ?? peak.stage.weightBytes ?? 0)
    : (cost.memory.weightBytes || 0);
  const barKv = perCardMode ? (peak.stage.kvBytes || 0) : (cost.memory.kvBytes || 0);
  const barState = perCardMode
    ? ((peak.stage.stateBytes || 0) + (peak.stage.speculativeStateBytes || 0))
    : ((cost.memory.stateBytes || 0) + (cost.memory.speculativeStateBytes || 0));
  const barBuffers = perCardMode ? (peak.stage.bufferBytes || 0) : (cost.memory.bufferBytes || 0);
  const barTotal = perCardMode ? peak.peakBytes : (cost.memory.totalBytes || 0);
  const showSingleCardCap = perCardMode && available > 0;
  const isOverCard = showSingleCardCap && barTotal > available;
  const vramScale = Math.max(barTotal, showSingleCardCap ? available : 0) * 1.02 || 1;
  const vpct = (bytes) => `${Math.max(0, ((bytes || 0) / vramScale) * 100)}%`;

  return (
    <>
      {(draftWeight > 0 || draftKvBytes > 0) && (
        <div className="cost-breakdown cost-rollup">
          {[
            [t(language, "cost.mainModel"), accounting.main.vramBytes],
            [t(language, "cost.draftModel"), accounting.draft.vramBytes],
            [english ? "Shared pools" : "共享池", accounting.shared.vramBytes],
            [t(language, "cost.grandTotal"), accounting.total.vramBytes],
          ].map(([label, value]) => (
            <span key={label} data-bytes={value}>
              <b>{label}</b>
              {formatBytes(value)}
            </span>
          ))}
        </div>
      )}

      <div className="cost-vram-bar" data-bar-scope={perCardMode ? "peak-card" : "model-total"}>
        <div className={`cvb-track${isOverCard ? " over" : ""}`}>
          <span className="cvb-seg cvb-weights" style={{ width: vpct(barWeights) }} />
          <span className="cvb-seg cvb-kv" style={{ width: vpct(barKv) }} />
          <span className="cvb-seg cvb-state" style={{ width: vpct(barState) }} />
          <span className="cvb-seg cvb-buffers" style={{ width: vpct(barBuffers) }} />
          {showSingleCardCap && (
            <span
              className="cvb-cap"
              style={{ left: `${Math.min(100, (available / vramScale) * 100)}%` }}
            />
          )}
        </div>
        <div className="cvb-legend">
          <span>
            <i className="cvb-dot cvb-weights" />
            {perCardMode ? (english ? "Peak card weights" : "最重卡权重") : t(language, "cost.weights")}{" "}
            {formatBytes(barWeights)}
          </span>
          <span>
            <i className="cvb-dot cvb-kv" />
            {t(language, "cost.kv")} {formatBytes(barKv)}
          </span>
          <span>
            <i className="cvb-dot cvb-buffers" />
            {english ? "Runtime/act" : "运行时/激活"} {formatBytes(barBuffers + barState)}
          </span>
          {showSingleCardCap && (
            <span className="cvb-cap-legend">
              ▏ {english ? "Card" : "单卡容量"} {formatBytes(available)}
            </span>
          )}
        </div>
      </div>

      <div className="cost-breakdown">
        {memoryBreakdownRows.map(([label, value]) => (
          <span key={label} data-bytes={value}>
            <b>{label}</b>
            {formatBytes(value)}
          </span>
        ))}
      </div>

      <div className="cost-breakdown cost-kv-ownership">
        {kvOwners.map(([owner, label]) => (
          <span key={owner} data-owner={owner} data-bytes={accounting[owner].kvBytes}>
            <b>{label}</b>
            {formatBytes(accounting[owner].kvBytes)}
          </span>
        ))}
      </div>
    </>
  );
}
