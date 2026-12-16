import assert from "node:assert/strict";
import test from "node:test";

import {
  clearEventBus,
  createEventBus,
  emit,
  EVENTS,
  on,
  showToast,
} from "../../src/daedalus/ui/static/js/state.js";

test("createEventBus delivers payloads to multiple listeners in registration order", () => {
  const bus = createEventBus();
  const seen = [];

  bus.on(EVENTS.RUN_SAVED, (detail) => seen.push(`first:${detail.runId}`));
  bus.on(EVENTS.RUN_SAVED, (detail) => seen.push(`second:${detail.runId}`));

  const count = bus.emit(EVENTS.RUN_SAVED, { runId: "run-42" });
  assert.equal(count, 2);
  assert.deepEqual(seen, ["first:run-42", "second:run-42"]);
});

test("unsubscribe removes only the target listener and is idempotent", () => {
  const bus = createEventBus();
  const calls = [];

  const offA = bus.on(EVENTS.WORKERS_CHANGED, () => calls.push("A"));
  bus.on(EVENTS.WORKERS_CHANGED, () => calls.push("B"));

  offA();
  offA(); // idempotent

  const count = bus.emit(EVENTS.WORKERS_CHANGED, { healthy_workers: 1 });
  assert.equal(count, 1);
  assert.deepEqual(calls, ["B"]);
});

test("unsubscribing during emit does not skip subsequent listeners", () => {
  const bus = createEventBus();
  const calls = [];

  let offFirst = () => {};
  offFirst = bus.on(EVENTS.NAVIGATE_VIEW, () => {
    calls.push("first");
    offFirst();
  });
  bus.on(EVENTS.NAVIGATE_VIEW, () => {
    calls.push("second");
  });

  bus.emit(EVENTS.NAVIGATE_VIEW, { view: "compare" });
  bus.emit(EVENTS.NAVIGATE_VIEW, { view: "gallery" });

  assert.deepEqual(calls, ["first", "second", "second"]);
});

test("error isolation: synchronous throws do not block later listeners", () => {
  const errors = [];
  const bus = createEventBus({
    onError: (err, eventName) => errors.push({ message: err.message, eventName }),
  });
  const calls = [];

  bus.on(EVENTS.LOAD_RUN, () => {
    calls.push("before-throw");
    throw new Error("boom");
  });
  bus.on(EVENTS.LOAD_RUN, (detail) => {
    calls.push(`after:${detail.runId}`);
  });

  const count = bus.emit(EVENTS.LOAD_RUN, { runId: "abc" });
  assert.equal(count, 2);
  assert.deepEqual(calls, ["before-throw", "after:abc"]);
  assert.deepEqual(errors, [{ message: "boom", eventName: EVENTS.LOAD_RUN }]);
});

test("error isolation: rejected async handlers report via onError without crashing", async () => {
  const errors = [];
  const bus = createEventBus({
    onError: (err, eventName) => errors.push({ message: err.message, eventName }),
  });
  const calls = [];

  bus.on(EVENTS.OPEN_WORKER_MODAL, async () => {
    calls.push("async-fail");
    throw new Error("async boom");
  });
  bus.on(EVENTS.OPEN_WORKER_MODAL, () => {
    calls.push("sync-ok");
  });

  bus.emit(EVENTS.OPEN_WORKER_MODAL);
  // Allow microtask queue to flush async rejection handler
  await new Promise((resolve) => setTimeout(resolve, 0));

  assert.deepEqual(calls, ["async-fail", "sync-ok"]);
  assert.deepEqual(errors, [{ message: "async boom", eventName: EVENTS.OPEN_WORKER_MODAL }]);
});

test("emitting with no listeners returns 0 and invalid arguments throw TypeError", () => {
  const bus = createEventBus();
  assert.equal(bus.emit("nonexistent:event", {}), 0);
  assert.throws(() => bus.on("", () => {}), TypeError);
  assert.throws(() => bus.on(EVENTS.RUN_SAVED, "not-a-fn"), TypeError);
});

test("default singleton bus (on/emit/clearEventBus) works with canonical EVENTS", () => {
  clearEventBus();
  const received = [];
  const unsub = on(EVENTS.CHECKPOINTS_UPDATED, (ckpts) => received.push(ckpts.length));

  emit(EVENTS.CHECKPOINTS_UPDATED, [{ id: "c1" }, { id: "c2" }]);
  unsub();
  emit(EVENTS.CHECKPOINTS_UPDATED, [{ id: "c3" }]);

  assert.deepEqual(received, [2]);
  clearEventBus();
});

test("showToast created while tab is hidden auto-dismisses once tab becomes visible", () => {
  const prevDocument = globalThis.document;
  const prevWindow = globalThis.window;

  const docListeners = new Map();
  const children = [];
  const timeouts = new Map();
  let nextTimerId = 1;

  const makeEl = () => {
    const classes = new Set();
    const listeners = new Map();
    const el = {
      className: "",
      textContent: "",
      tabIndex: -1,
      classList: {
        add: (c) => classes.add(c),
        contains: (c) => classes.has(c),
      },
      addEventListener: (type, fn) => {
        if (!listeners.has(type)) listeners.set(type, []);
        listeners.get(type).push(fn);
      },
      remove: () => {
        const idx = children.indexOf(el);
        if (idx >= 0) children.splice(idx, 1);
      },
    };
    return el;
  };

  const container = {
    get children() {
      return children;
    },
    appendChild: (el) => {
      children.push(el);
      return el;
    },
  };

  globalThis.window = {
    setTimeout: (fn) => {
      const id = nextTimerId++;
      timeouts.set(id, fn);
      return id;
    },
    clearTimeout: (id) => {
      timeouts.delete(id);
    },
  };
  globalThis.document = {
    hidden: true,
    getElementById: (id) => (id === "toast-container" ? container : null),
    createElement: () => makeEl(),
    addEventListener: (type, fn) => {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    removeEventListener: (type, fn) => {
      const list = docListeners.get(type) || [];
      docListeners.set(
        type,
        list.filter((item) => item !== fn)
      );
    },
  };

  try {
    showToast("Saved Comparison", { duration: 2000 });
    assert.equal(children.length, 1);
    assert.equal(timeouts.size, 0, "must not start dismiss timer while tab is hidden");

    // Tab returns to foreground -> visibilitychange schedules auto-dismiss
    globalThis.document.hidden = false;
    for (const fn of [...(docListeners.get("visibilitychange") || [])]) {
      fn();
    }
    assert.equal(timeouts.size, 1, "must schedule dismiss timer once tab becomes visible");

    // Fire dismiss timer, then remove fallback timer
    const [dismissFn] = [...timeouts.values()];
    timeouts.clear();
    dismissFn();
    assert.equal(children[0].classList.contains("is-leaving"), true);

    const [removeFn] = [...timeouts.values()];
    timeouts.clear();
    removeFn();
    assert.equal(children.length, 0);
  } finally {
    globalThis.document = prevDocument;
    globalThis.window = prevWindow;
  }
});
