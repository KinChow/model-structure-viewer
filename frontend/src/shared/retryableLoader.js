/**
 * Memoize an async module/resource loader while automatically clearing the
 * cached promise on rejection so transient dynamic-import failures can recover
 * on subsequent attempts.
 */
export function createRetryableLoader(load) {
  let cachedPromise = null;
  return function loadCached() {
    if (!cachedPromise) {
      cachedPromise = Promise.resolve().then(load).catch((error) => {
        cachedPromise = null;
        throw error;
      });
    }
    return cachedPromise;
  };
}
