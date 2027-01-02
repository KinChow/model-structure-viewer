import assert from "node:assert/strict";
import test from "node:test";
import { packElkGeometry } from "../elkGeometry.js";

test("ELK geometry keeps absolute compound coordinates and excludes layout-only routes", () => {
  const section = { startPoint: { x: 1.5, y: 2.25 }, bendPoints: [{ x: 4, y: 2.25 }], endPoint: { x: 4, y: 9 } };
  const packed = packElkGeometry({
    id: "wrapper", x: 3, y: 8,
    children: [{
      id: "0", x: 10.125, y: 5.5, width: 100, height: 200,
      children: [{ id: "1", x: 9, y: 14, width: 40, height: 50 }],
      edges: [{ id: "2", sections: [section] }, { id: "__elk_order__0", sections: [section] }, { id: "3" }],
    }],
  });
  const cloned = structuredClone(packed, {
    transfer: Object.values(packed).map((values) => values.buffer),
  });
  assert.equal(packed.coordinates.byteLength, 0);
  assert.deepEqual([...cloned.nodeIds], [0, 1]);
  assert.deepEqual([...cloned.boxes], [13.125, 13.5, 100, 200, 22.125, 27.5, 40, 50]);
  assert.deepEqual([...cloned.edgeIds], [2]);
  assert.deepEqual([...cloned.routeOffsets], [0, 6]);
  assert.deepEqual([...cloned.coordinates], [14.625, 15.75, 17.125, 15.75, 17.125, 22.5]);
});
