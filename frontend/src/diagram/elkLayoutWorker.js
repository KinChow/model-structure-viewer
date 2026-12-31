import "elkjs/lib/elk-worker.min.js";
import { layoutWithSubgraphReuse } from "./elkSubgraphReuse.js";

// elkjs installs a synchronous dispatcher on this worker.
const dispatch = self.onmessage;
const postMessage = self.postMessage;
function solve(request, graph) {
  let reply;
  self.postMessage = (message) => { reply = message; };
  try {
    dispatch({ data: { ...request, graph } });
  } finally {
    self.postMessage = postMessage;
  }
  if (reply.error) throw reply.error;
  return reply.data;
}

self.onmessage = async (event) => {
  if (event.data?.cmd !== "layout") {
    dispatch(event);
    return;
  }
  const { id, graph } = event.data;
  try {
    const data = await layoutWithSubgraphReuse(graph, (input) => solve(event.data, input), {
      onFallback: ({ errorMessage, fallbackMs, fallbackCount }) => {
        if (typeof console !== "undefined" && typeof console.warn === "function") {
          console.warn(
            `[elkLayoutWorker] subgraph reuse fallback #${fallbackCount} (${fallbackMs.toFixed(1)}ms): ${errorMessage}`,
          );
        }
      },
    });
    postMessage.call(self, { id, data }, [
      data.nodeIds.buffer,
      data.boxes.buffer,
      data.edgeIds.buffer,
      data.routeOffsets.buffer,
      data.coordinates.buffer,
    ]);
  } catch (error) {
    postMessage.call(self, { id, error });
  }
};
