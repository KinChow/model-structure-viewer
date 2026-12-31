import assert from "node:assert/strict";
import test from "node:test";
import { CONFIDENCE_VALUES, validateChipEntry } from "../chips/chipValidation.js";

test("validateChipEntry validates non-object, required fields, confidence enum, and valid entries", () => {
  assert.deepEqual(validateChipEntry(null), [{ code: "chip.notObject" }]);
  assert.deepEqual(validateChipEntry("not-an-object"), [{ code: "chip.notObject" }]);

  const missingAll = validateChipEntry({});
  assert.deepEqual(
    missingAll.map((e) => e.params.field),
    ["id", "vendor", "name", "source"],
  );

  const badConfidence = validateChipEntry({
    id: "test-gpu",
    vendor: "Acme",
    name: "Acme X1",
    source: "https://example.com",
    confidence: "rumor",
  });
  assert.deepEqual(badConfidence, [{ code: "chip.unknownConfidence", params: { value: "rumor" } }]);

  for (const confidence of CONFIDENCE_VALUES) {
    assert.deepEqual(validateChipEntry({
      id: "test-gpu",
      vendor: "Acme",
      name: "Acme X1",
      source: "https://example.com",
      confidence,
    }), []);
  }
});
