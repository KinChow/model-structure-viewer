import { formatBytes } from "../../formatters.js";
import { t } from "../../i18n/format.js";

/**
 * VRAM stacked bar, main/draft/shared rollup, memory breakdown, and KV ownership strip.
 */
export default function CostVramCard({
  cost,
  accounting,
  available,
  language,
  english,
  memoryBreakdownRows,
  kvOwners,
}) {
  const draftWeight = accounting?.draft.weightBytes || 0;
  const draftKvBytes = cost?.memory.draftKvBytes || 0;
  const vramScale = Math.max(cost.memory.totalBytes || 0, available || 0) * 1.02 || 1;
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

      <div className="cost-vram-bar">
        <div className={`cvb-track${(cost.memory.totalBytes || 0) > available && available > 0 ? " over" : ""}`}>
          <span className="cvb-seg cvb-weights" style={{ width: vpct(cost.memory.weightBytes) }} />
          <span className="cvb-seg cvb-kv" style={{ width: vpct(cost.memory.kvBytes) }} />
          <span className="cvb-seg cvb-state" style={{ width: vpct(cost.memory.stateBytes) }} />
          <span className="cvb-seg cvb-buffers" style={{ width: vpct(cost.memory.bufferBytes || 0) }} />
          {available > 0 && (
            <span
              className="cvb-cap"
              style={{ left: `${Math.min(100, (available / vramScale) * 100)}%` }}
            />
          )}
        </div>
        <div className="cvb-legend">
          <span>
            <i className="cvb-dot cvb-weights" />
            {t(language, "cost.weights")} {formatBytes(cost.memory.weightBytes)}
          </span>
          <span>
            <i className="cvb-dot cvb-kv" />
            {t(language, "cost.kv")} {formatBytes(cost.memory.kvBytes)}
          </span>
          <span>
            <i className="cvb-dot cvb-buffers" />
            {english ? "Runtime/act" : "运行时/激活"}{" "}
            {formatBytes((cost.memory.bufferBytes || 0) + (cost.memory.stateBytes || 0))}
          </span>
          {available > 0 && (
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
