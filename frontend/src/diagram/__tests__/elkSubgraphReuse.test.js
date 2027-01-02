import assert from "node:assert/strict";
import test from "node:test";
import Elk from "elkjs/lib/elk.bundled.js";
import { packElkGeometry } from "../elkGeometry.js";
import {
  getSubgraphReuseDiagnostics,
  layoutWithSubgraphReuse,
  resetSubgraphReuseDiagnostics,
} from "../elkSubgraphReuse.js";

const elk = new Elk({ algorithms: ["layered"] });
const portOptions = { "elk.portConstraints": "FIXED_SIDE", "elk.portAlignment.default": "CENTER" };
const options = (direction) => ({
  ...portOptions, "elk.algorithm": "layered", "elk.direction": direction, "elk.edgeRouting": "ORTHOGONAL",
});
const port = (id, side) => ({ id: String(id), layoutOptions: { "elk.port.side": side } });
const edge = (id, from, to) => ({ id: String(id), sources: [String(from)], targets: [String(to)] });
const leaf = (id, width = 60) => ({
  id: String(id), width, height: 25, layoutOptions: portOptions,
  ports: [port(id + 1, "NORTH"), port(id + 2, "SOUTH")],
});
function block(id) {
  return {
    id: String(id), layoutOptions: options("DOWN"),
    ports: [port(id + 1, "WEST"), port(id + 2, "EAST")],
    children: [leaf(id + 3), leaf(id + 6), leaf(id + 9)],
    edges: [edge(id + 12, id + 5, id + 7), edge(`__elk_order__${id}`, id + 8, id + 10)],
  };
}
const graph = () => ({
  id: "root", layoutOptions: options("RIGHT"),
  children: [block(1), block(21)],
  edges: [edge(41, 3, 22)],
});

test("identical compounds share a solve and retain their IDs, bounds and inner and outer routes", async () => {
  resetSubgraphReuseDiagnostics();
  const input = graph();
  const baseline = packElkGeometry(await elk.layout(structuredClone(input)));
  const solves = [];
  const geometry = await layoutWithSubgraphReuse(input, (request) => {
    solves.push(request);
    return elk.layout(request);
  });
  assert.deepEqual(geometry, baseline);
  assert.deepEqual([...geometry.edgeIds], [41, 13, 33]);
  assert.deepEqual(solves.map(({ id }) => id), ["1", "root"]);
  assert.ok(solves[1].children.every((child) => Number.isFinite(child.width) && !child.children));
  const diag = getSubgraphReuseDiagnostics();
  assert.equal(diag.fallbackCount, 0);
  assert.equal(diag.lastFallbackMs, null);
  assert.equal(diag.lastFallbackError, null);
  assert.equal(diag.totalReuseHits, 2);
});

test("compounds with different sizes, wiring or boundary bridges are solved in place", async () => {
  for (const change of [
    (a, b) => { b.children[1].width += 1; },
    (a, b) => { b.edges[0].targets = ["31"]; },
    (a, b) => {
      a.edges.push(edge(42, 2, 5));
      b.edges.push(edge(43, 22, 25));
    },
  ]) {
    const input = graph();
    change(...input.children);
    const solves = [];
    const geometry = await layoutWithSubgraphReuse(input, (request) => {
      solves.push(request.id);
      return elk.layout(request);
    });
    assert.deepEqual(solves, ["root"]);
    assert.equal(geometry.nodeIds.length, 8);
  }
});

test("a failed reduced solve retries with the original hierarchy and records fallback diagnostics", async () => {
  resetSubgraphReuseDiagnostics();
  const input = graph();
  const baseline = packElkGeometry(await elk.layout(structuredClone(input)));
  const calls = [];
  const fallbackEvents = [];
  const geometry = await layoutWithSubgraphReuse(input, (request) => {
    calls.push(request.id);
    if (request.id === "root" && !request.children[0].children) {
      request.children.length = 0;
      throw new Error("reduced layout failed");
    }
    return elk.layout(request);
  }, {
    onFallback: (event) => fallbackEvents.push(event),
  });
  assert.deepEqual(calls, ["1", "root", "root"]);
  assert.deepEqual(geometry, baseline);

  const diag = getSubgraphReuseDiagnostics();
  assert.equal(diag.fallbackCount, 1);
  assert.equal(diag.lastFallbackError, "reduced layout failed");
  assert.equal(typeof diag.lastFallbackMs, "number");
  assert.ok(diag.lastFallbackMs >= 0);
  assert.equal(diag.totalReuseHits, 0);

  assert.equal(fallbackEvents.length, 1);
  assert.equal(fallbackEvents[0].errorMessage, "reduced layout failed");
  assert.equal(fallbackEvents[0].fallbackCount, 1);
  assert.equal(fallbackEvents[0].graphId, "root");
  assert.ok(fallbackEvents[0].fallbackMs >= 0);

  resetSubgraphReuseDiagnostics();
  assert.deepEqual(getSubgraphReuseDiagnostics(), {
    fallbackCount: 0,
    lastFallbackMs: null,
    lastFallbackError: null,
    totalReuseHits: 0,
  });
});
