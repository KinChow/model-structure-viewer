import assert from "node:assert/strict";
import test from "node:test";
import { mountHook } from "../../__tests__/mountHook.js";
import { useDialog } from "../useDialog.js";

class FakeHTMLElement {
  constructor(name) {
    this.name = name;
    this.attrs = new Map();
    this.focused = 0;
  }
  focus() {
    this.focused += 1;
    globalThis.document.activeElement = this;
  }
  setAttribute(key, value) {
    this.attrs.set(key, value);
  }
}

function installFakeDom() {
  const prevDocument = globalThis.document;
  const prevHTMLElement = globalThis.HTMLElement;
  const listeners = new Map();
  globalThis.HTMLElement = FakeHTMLElement;
  globalThis.document = {
    activeElement: null,
    addEventListener(type, fn, capture) {
      listeners.set(`${type}:${Boolean(capture)}`, fn);
    },
    removeEventListener(type, fn, capture) {
      const key = `${type}:${Boolean(capture)}`;
      if (listeners.get(key) === fn) listeners.delete(key);
    },
    dispatchKey(event) {
      for (const [key, fn] of listeners.entries()) {
        if (key.startsWith("keydown:")) fn(event);
      }
    },
  };
  return () => {
    globalThis.document = prevDocument;
    globalThis.HTMLElement = prevHTMLElement;
  };
}

test("useDialog focuses first control, traps Tab/Shift+Tab, closes on Escape, and restores trigger focus", () => {
  const restore = installFakeDom();
  try {
    const trigger = new FakeHTMLElement("trigger");
    const first = new FakeHTMLElement("first");
    const last = new FakeHTMLElement("last");
    globalThis.document.activeElement = trigger;

    let closed = 0;
    const panel = new FakeHTMLElement("panel");
    panel.querySelectorAll = () => [first, last];
    const panelRef = { current: panel };

    const hook = mountHook((props) => useDialog(props), {
      open: false,
      onClose: () => { closed += 1; },
      panelRef,
    });
    assert.equal(globalThis.document.activeElement, trigger);

    // Open -> moves focus to first focusable element
    hook.render({ open: true, onClose: () => { closed += 1; }, panelRef });
    assert.equal(globalThis.document.activeElement, first);

    // Shift+Tab on first wraps to last
    let prevented = 0;
    globalThis.document.dispatchKey({ key: "Tab", shiftKey: true, preventDefault: () => { prevented += 1; } });
    assert.equal(globalThis.document.activeElement, last);
    assert.equal(prevented, 1);

    // Tab on last wraps to first
    globalThis.document.dispatchKey({ key: "Tab", shiftKey: false, preventDefault: () => { prevented += 1; } });
    assert.equal(globalThis.document.activeElement, first);
    assert.equal(prevented, 2);

    // Unrelated key does nothing
    globalThis.document.dispatchKey({ key: "Enter", shiftKey: false, preventDefault: () => { prevented += 1; } });
    assert.equal(prevented, 2);

    // Escape calls onClose
    globalThis.document.dispatchKey({ key: "Escape", preventDefault: () => { prevented += 1; } });
    assert.equal(closed, 1);
    assert.equal(prevented, 3);

    // Closing restores focus to trigger
    hook.render({ open: false, onClose: () => { closed += 1; }, panelRef });
    assert.equal(globalThis.document.activeElement, trigger);

    // Panel without focusable children falls back to focusing panel with tabindex=-1
    const emptyPanel = new FakeHTMLElement("emptyPanel");
    emptyPanel.querySelectorAll = () => [];
    hook.render({ open: true, onClose: () => {}, panelRef: { current: emptyPanel } });
    assert.equal(emptyPanel.attrs.get("tabindex"), "-1");
    assert.equal(globalThis.document.activeElement, emptyPanel);
    globalThis.document.dispatchKey({ key: "Tab", shiftKey: false, preventDefault: () => { prevented += 1; } });
    assert.equal(prevented, 4);

    hook.unmount();
    assert.equal(globalThis.document.activeElement, trigger);
  } finally {
    restore();
  }
});
