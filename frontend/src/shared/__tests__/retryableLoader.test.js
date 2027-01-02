import assert from "node:assert/strict";
import test from "node:test";
import { createRetryableLoader } from "../retryableLoader.js";

test("createRetryableLoader caches resolved results and recovers cleanly after transient rejection", async () => {
  let attempts = 0;
  const loader = createRetryableLoader(async () => {
    attempts += 1;
    if (attempts === 1) throw new Error("transient chunk failure");
    return { ok: true, attempt: attempts };
  });

  await assert.rejects(() => loader(), /transient chunk failure/);
  const firstSuccess = await loader();
  const cachedSuccess = await loader();
  assert.equal(attempts, 2);
  assert.equal(firstSuccess, cachedSuccess);
  assert.deepEqual(firstSuccess, { ok: true, attempt: 2 });
});
