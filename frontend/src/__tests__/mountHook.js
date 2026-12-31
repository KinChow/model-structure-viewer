import React from "react";

function depsEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  return a.every((value, index) => Object.is(value, b[index]));
}

/**
 * Lightweight React hook test harness for node:test without requiring jsdom.
 * Supports useState, useRef, useMemo, useCallback, and useEffect with cleanup.
 */
export function mountHook(renderFn, initialProps) {
  const internals = React.__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE;
  const hooks = [];
  const pendingEffects = [];
  let hookIndex = 0;
  let currentProps = initialProps;
  let currentResult;

  const dispatcher = {
    useState(initial) {
      const idx = hookIndex++;
      if (!(idx in hooks)) {
        hooks[idx] = { value: typeof initial === "function" ? initial() : initial };
      }
      const cell = hooks[idx];
      const setState = (next) => {
        const value = typeof next === "function" ? next(cell.value) : next;
        if (!Object.is(cell.value, value)) {
          cell.value = value;
          rerender(currentProps);
        }
      };
      return [cell.value, setState];
    },
    useRef(initial) {
      const idx = hookIndex++;
      if (!(idx in hooks)) hooks[idx] = { current: initial };
      return hooks[idx];
    },
    useMemo(factory, deps) {
      const idx = hookIndex++;
      const prev = hooks[idx];
      if (!prev || !depsEqual(prev.deps, deps)) {
        hooks[idx] = { value: factory(), deps };
      }
      return hooks[idx].value;
    },
    useCallback(fn, deps) {
      return dispatcher.useMemo(() => fn, deps);
    },
    useEffect(effect, deps) {
      const idx = hookIndex++;
      const prev = hooks[idx];
      if (!prev || !depsEqual(prev.deps, deps)) {
        pendingEffects.push({ idx, effect, deps, prevCleanup: prev?.cleanup });
      }
    },
  };

  function flushEffects() {
    while (pendingEffects.length > 0) {
      const item = pendingEffects.shift();
      item.prevCleanup?.();
      // Record deps before running the effect so synchronous setState calls
      // inside mount/update effects do not re-enqueue the same effect.
      hooks[item.idx] = { deps: item.deps, cleanup: undefined };
      const cleanup = item.effect();
      if (typeof cleanup === "function") {
        hooks[item.idx].cleanup = cleanup;
      }
    }
  }

  function rerender(props = currentProps) {
    currentProps = props;
    hookIndex = 0;
    const prevH = internals.H;
    internals.H = dispatcher;
    try {
      currentResult = renderFn(props);
    } finally {
      internals.H = prevH;
    }
    flushEffects();
    return currentResult;
  }

  function unmount() {
    for (const hook of hooks) {
      if (hook && typeof hook.cleanup === "function") {
        hook.cleanup();
      }
    }
  }

  rerender(initialProps);
  return {
    render: rerender,
    result: () => currentResult,
    unmount,
  };
}
