import assert from "node:assert/strict";
import test from "node:test";

const posted = [];
const previousSelf = globalThis.self;
let workerLoaded = false;

async function ensureWorker() {
  if (workerLoaded) return;
  globalThis.self = {
    onmessage: null,
    postMessage(message, transfer) {
      posted.push({ message, transfer });
    },
  };
  await import("../elkLayoutWorker.js");
  workerLoaded = true;
}

test.after(() => {
  if (previousSelf === undefined) delete globalThis.self;
  else globalThis.self = previousSelf;
});

function sampleCompoundGraph() {
  const mkLayer = (prefix) => ({
    id: prefix,
    layoutOptions: { "elk.algorithm": "layered", "elk.direction": "DOWN" },
    ports: [
      { id: `${prefix}_in`, layoutOptions: { "elk.port.side": "NORTH" } },
      { id: `${prefix}_out`, layoutOptions: { "elk.port.side": "SOUTH" } },
    ],
    children: [
      {
        id: `${prefix}_a`,
        width: 120,
        height: 44,
        ports: [
          { id: `${prefix}_a_in`, layoutOptions: { "elk.port.side": "NORTH" } },
          { id: `${prefix}_a_out`, layoutOptions: { "elk.port.side": "SOUTH" } },
        ],
      },
      {
        id: `${prefix}_b`,
        width: 120,
        height: 44,
        ports: [
          { id: `${prefix}_b_in`, layoutOptions: { "elk.port.side": "NORTH" } },
          { id: `${prefix}_b_out`, layoutOptions: { "elk.port.side": "SOUTH" } },
        ],
      },
    ],
    edges: [
      { id: `${prefix}_e`, sources: [`${prefix}_a_out`], targets: [`${prefix}_b_in`] },
    ],
  });

  // Use numeric string IDs matching packElkGeometry's Uint32Array contract.
  return {
    id: "__elk_only_root__",
    layoutOptions: { "elk.algorithm": "layered", "elk.direction": "RIGHT" },
    children: [
      {
        id: "0",
        layoutOptions: { "elk.algorithm": "layered", "elk.direction": "RIGHT" },
        children: [
          {
            id: "1",
            layoutOptions: { "elk.algorithm": "layered", "elk.direction": "DOWN" },
            ports: [
              { id: "100", layoutOptions: { "elk.port.side": "WEST" } },
              { id: "101", layoutOptions: { "elk.port.side": "EAST" } },
            ],
            children: [
              { id: "2", width: 120, height: 44, ports: [{ id: "102", layoutOptions: { "elk.port.side": "SOUTH" } }] },
              { id: "3", width: 120, height: 44, ports: [{ id: "103", layoutOptions: { "elk.port.side": "NORTH" } }] },
            ],
            edges: [{ id: "10", sources: ["102"], targets: ["103"] }],
          },
          {
            id: "4",
            layoutOptions: { "elk.algorithm": "layered", "elk.direction": "DOWN" },
            ports: [
              { id: "104", layoutOptions: { "elk.port.side": "WEST" } },
              { id: "105", layoutOptions: { "elk.port.side": "EAST" } },
            ],
            children: [
              { id: "5", width: 120, height: 44, ports: [{ id: "106", layoutOptions: { "elk.port.side": "SOUTH" } }] },
              { id: "6", width: 120, height: 44, ports: [{ id: "107", layoutOptions: { "elk.port.side": "NORTH" } }] },
            ],
            edges: [{ id: "11", sources: ["106"], targets: ["107"] }],
          },
        ],
        edges: [{ id: "12", sources: ["101"], targets: ["104"] }],
      },
    ],
    // Keep unused helper reference clear
    _unused: mkLayer,
  };
}

test("elkLayoutWorker forwards non-layout commands to underlying elkjs dispatcher", async () => {
  await ensureWorker();
  posted.length = 0;

  await globalThis.self.onmessage({ data: { id: 1, cmd: "register", algorithms: ["layered"] } });
  await globalThis.self.onmessage({ data: { id: 2, cmd: "algorithms" } });

  assert.equal(posted.length, 2);
  assert.equal(posted[0].message.id, 1);
  assert.equal(posted[0].transfer, undefined);
  assert.equal(posted[1].message.id, 2);
  assert.ok(Array.isArray(posted[1].message.data));
  assert.ok(posted[1].message.data.some((alg) => String(alg?.id ?? alg).includes("layered")));
});

test("elkLayoutWorker layout command produces 1-request-1-reply with transferable typed buffers", async () => {
  await ensureWorker();
  posted.length = 0;

  const { _unused, ...graph } = sampleCompoundGraph();
  await globalThis.self.onmessage({ data: { id: 10, cmd: "layout", graph } });

  assert.equal(posted.length, 1);
  const { message, transfer } = posted[0];
  assert.equal(message.id, 10);
  assert.equal(message.error, undefined);

  const { data } = message;
  assert.ok(data.nodeIds instanceof Uint32Array);
  assert.ok(data.boxes instanceof Float64Array);
  assert.ok(data.edgeIds instanceof Uint32Array);
  assert.ok(data.routeOffsets instanceof Uint32Array);
  assert.ok(data.coordinates instanceof Float64Array);
  assert.equal(data.boxes.length, data.nodeIds.length * 4);
  assert.ok(data.nodeIds.length >= 7);
  assert.ok(data.edgeIds.length >= 3);
  assert.equal(transfer.length, 5);
  assert.deepEqual(transfer, [
    data.nodeIds.buffer,
    data.boxes.buffer,
    data.edgeIds.buffer,
    data.routeOffsets.buffer,
    data.coordinates.buffer,
  ]);
});

test("elkLayoutWorker propagates errors on invalid input and remains healthy for subsequent requests", async () => {
  await ensureWorker();
  posted.length = 0;

  // 1. Invalid graph triggers error reply without throwing out of onmessage.
  await globalThis.self.onmessage({
    data: {
      id: 20,
      cmd: "layout",
      graph: {
        id: "0",
        children: [{ id: "1", width: 10, height: 10 }],
        edges: [{ id: "bad", sources: ["missing-node"], targets: ["1"] }],
      },
    },
  });

  assert.equal(posted.length, 1);
  assert.equal(posted[0].message.id, 20);
  assert.ok(posted[0].message.error);
  assert.equal(posted[0].message.data, undefined);

  // 2. Subsequent valid layout request succeeds cleanly (postMessage restored, worker healthy).
  posted.length = 0;
  const { _unused, ...validGraph } = sampleCompoundGraph();
  await globalThis.self.onmessage({ data: { id: 21, cmd: "layout", graph: validGraph } });

  assert.equal(posted.length, 1);
  assert.equal(posted[0].message.id, 21);
  assert.equal(posted[0].message.error, undefined);
  assert.ok(posted[0].message.data.nodeIds instanceof Uint32Array);
  assert.equal(posted[0].transfer.length, 5);
});
