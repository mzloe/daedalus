import assert from "node:assert/strict";
import test from "node:test";

import { requestJson, streamNdjson } from "../../src/daedalus/ui/static/js/api.js";

function makeChunkedResponse(chunks, { status = 200, headers = {} } = {}) {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(typeof chunk === "string" ? encoder.encode(chunk) : chunk);
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status,
    headers: { "Content-Type": "application/x-ndjson", ...headers },
  });
}

test("requestJson performs GET with Accept header and parses JSON payload", async () => {
  const calls = [];
  const mockFetch = async (url, init) => {
    calls.push({ url, init });
    return new Response(JSON.stringify({ ok: true, mode: "local" }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  const data = await requestJson("/api/health", { fetchImpl: mockFetch });
  assert.deepEqual(data, { ok: true, mode: "local" });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "/api/health");
  assert.equal(calls[0].init.method, "GET");
  assert.equal(calls[0].init.headers.Accept, "application/json");
  assert.equal(calls[0].init.body, undefined);
});

test("requestJson serializes object body for POST and sets Content-Type", async () => {
  let seenInit = null;
  const mockFetch = async (_url, init) => {
    seenInit = init;
    return new Response(JSON.stringify({ id: "w1" }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };

  const data = await requestJson("/api/workers", {
    method: "POST",
    body: { url: "https://example.test", token: "tok" },
    fetchImpl: mockFetch,
  });

  assert.deepEqual(data, { id: "w1" });
  assert.equal(seenInit.method, "POST");
  assert.equal(seenInit.headers["Content-Type"], "application/json");
  assert.deepEqual(JSON.parse(seenInit.body), { url: "https://example.test", token: "tok" });
});

test("requestJson extracts FastAPI detail and attaches status on HTTP error", async () => {
  const mockFetch = async () =>
    new Response(JSON.stringify({ detail: "Worker pool exhausted" }), {
      status: 503,
      headers: { "Content-Type": "application/json" },
    });

  await assert.rejects(
    () =>
      requestJson("/api/compare/run", {
        method: "POST",
        body: {},
        fallbackError: "Comparison failed",
        fetchImpl: mockFetch,
      }),
    (err) => {
      assert.equal(err.message, "Worker pool exhausted");
      assert.equal(err.status, 503);
      assert.equal(err.detail, "Worker pool exhausted");
      return true;
    }
  );
});

test("requestJson falls back to fallbackError + status when error body is non-JSON", async () => {
  const mockFetch = async () => new Response("Bad Gateway", { status: 502 });

  await assert.rejects(
    () =>
      requestJson("/api/bootstrap", {
        fallbackError: "Bootstrap request failed",
        fetchImpl: mockFetch,
      }),
    (err) => {
      assert.equal(err.message, "Bootstrap request failed (502)");
      assert.equal(err.status, 502);
      return true;
    }
  );
});

test("streamNdjson parses chunk-split lines, multi-byte UTF-8 splits, blank lines, and trailing line without newline", async () => {
  const encoder = new TextEncoder();
  const emojiLine = JSON.stringify({ event: "slot_completed", label: "Style · ✨" }) + "\n";
  const emojiBytes = encoder.encode(emojiLine);
  // Split right in the middle of the 3-byte UTF-8 sequence for ✨
  const splitAt = emojiBytes.length - 5;

  const chunks = [
    '{"event":"plan","slots":',
    '2}\r\n\n',
    emojiBytes.slice(0, splitAt),
    emojiBytes.slice(splitAt),
    '{"event":"run_saved","run_id":"r-99"}', // intentionally no trailing newline
  ];

  const events = [];
  const mockFetch = async (url, init) => {
    assert.equal(url, "/api/compare/run");
    assert.equal(init.method, "POST");
    assert.equal(init.headers.Accept, "application/x-ndjson");
    assert.deepEqual(JSON.parse(init.body), { prompt: "dragon" });
    return makeChunkedResponse(chunks);
  };

  await streamNdjson("/api/compare/run", { prompt: "dragon" }, (ev) => events.push(ev), {
    fetchImpl: mockFetch,
  });

  assert.deepEqual(events, [
    { event: "plan", slots: 2 },
    { event: "slot_completed", label: "Style · ✨" },
    { event: "run_saved", run_id: "r-99" },
  ]);
});

test("streamNdjson falls back cleanly when Response has no ReadableStream body", async () => {
  const events = [];
  const mockFetch = async () => ({
    ok: true,
    status: 200,
    body: null,
    text: async () => '{"event":"a"}\n\n{"event":"b"}',
  });

  await streamNdjson("/api/benchmark/run", { suite_id: "s1" }, (ev) => events.push(ev), {
    fetchImpl: mockFetch,
  });

  assert.deepEqual(events, [{ event: "a" }, { event: "b" }]);
});

test("streamNdjson surfaces HTTP error detail and status", async () => {
  const mockFetch = async () =>
    new Response(JSON.stringify({ detail: "No remote Workers connected" }), {
      status: 503,
      headers: { "Content-Type": "application/json" },
    });

  await assert.rejects(
    () =>
      streamNdjson("/api/benchmark/run", {}, () => {}, {
        fallbackError: "Benchmark request failed",
        fetchImpl: mockFetch,
      }),
    (err) => {
      assert.equal(err.status, 503);
      assert.equal(err.detail, "No remote Workers connected");
      assert.equal(err.message, "No remote Workers connected");
      return true;
    }
  );
});

test("streamNdjson forwards AbortSignal to fetch", async () => {
  const controller = new AbortController();
  let capturedSignal = null;
  const mockFetch = async (_url, init) => {
    capturedSignal = init.signal;
    const err = new Error("Aborted");
    err.name = "AbortError";
    throw err;
  };

  controller.abort();
  await assert.rejects(
    () =>
      streamNdjson("/api/compare/run", {}, () => {}, {
        signal: controller.signal,
        fetchImpl: mockFetch,
      }),
    (err) => err.name === "AbortError"
  );
  assert.equal(capturedSignal, controller.signal);
});
