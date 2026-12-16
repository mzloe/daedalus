/**
 * Thin fetch client for the Daedalus Studio FastAPI backend.
 * Unifies JSON requests via `requestJson` and NDJSON streams via `streamNdjson`.
 */

async function readErrorDetail(res, fallback) {
  try {
    const data = await res.json();
    if (data && typeof data.detail === "string" && data.detail.trim()) {
      return data.detail.trim();
    }
    if (data && data.detail != null) {
      return JSON.stringify(data.detail);
    }
  } catch {
    // Fall back to status-formatted message when response is not JSON
  }
  return `${fallback} (${res.status})`;
}

async function createHttpError(res, fallbackError) {
  const detail = await readErrorDetail(res, fallbackError);
  const err = new Error(detail);
  err.status = res.status;
  err.detail = detail;
  return err;
}

/**
 * Perform a JSON HTTP request with unified header setup, status checks, and error detail extraction.
 */
export async function requestJson(
  url,
  {
    method = "GET",
    body = undefined,
    headers = {},
    signal = undefined,
    fallbackError = "Request failed",
    fetchImpl = fetch,
  } = {}
) {
  const mergedHeaders = { Accept: "application/json", ...headers };
  const init = { method, headers: mergedHeaders };

  if (signal !== undefined) {
    init.signal = signal;
  }
  if (body !== undefined) {
    if (!("Content-Type" in mergedHeaders) && !("content-type" in mergedHeaders)) {
      mergedHeaders["Content-Type"] = "application/json";
    }
    init.body = typeof body === "string" ? body : JSON.stringify(body);
  }

  const res = await fetchImpl(url, init);
  if (!res.ok) {
    throw await createHttpError(res, fallbackError);
  }
  return res.json();
}

/**
 * POST a JSON payload and stream newline-delimited JSON (NDJSON) events cleanly,
 * handling chunk splits, UTF-8 decoding, trailing line flush, HTTP errors, and abort signals.
 */
export async function streamNdjson(
  url,
  payload,
  onEvent,
  {
    signal = undefined,
    headers = {},
    fallbackError = "Stream request failed",
    fetchImpl = fetch,
  } = {}
) {
  const init = {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/x-ndjson",
      ...headers,
    },
    body: JSON.stringify(payload ?? {}),
  };
  if (signal !== undefined) {
    init.signal = signal;
  }

  const res = await fetchImpl(url, init);
  if (!res.ok) {
    throw await createHttpError(res, fallbackError);
  }

  const emitLine = (rawLine) => {
    const trimmed = rawLine.trim();
    if (!trimmed) return;
    if (onEvent) {
      onEvent(JSON.parse(trimmed));
    }
  };

  if (!res.body || typeof res.body.getReader !== "function") {
    const text = await res.text();
    for (const line of text.split("\n")) {
      emitLine(line);
    }
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newlineIdx = buffer.indexOf("\n");
      while (newlineIdx !== -1) {
        const line = buffer.slice(0, newlineIdx);
        buffer = buffer.slice(newlineIdx + 1);
        emitLine(line);
        newlineIdx = buffer.indexOf("\n");
      }
    }

    buffer += decoder.decode();
    for (const line of buffer.split("\n")) {
      emitLine(line);
    }
  } finally {
    reader.releaseLock?.();
  }
}

/* ============================================================================
 * STUDIO CORE & RUNS API
 * ========================================================================== */

export function fetchBootstrap() {
  return requestJson("/api/bootstrap", { fallbackError: "Bootstrap request failed" });
}

export function fetchRuns({ origin = "all", kind = "all", search = "" } = {}) {
  const params = new URLSearchParams();
  if (origin && origin !== "all") params.set("origin", origin);
  if (kind && kind !== "all") params.set("kind", kind);
  if (search && search.trim()) params.set("search", search.trim());
  const qs = params.toString();
  const url = qs ? `/api/runs?${qs}` : "/api/runs";
  return requestJson(url, { fallbackError: "Failed to fetch runs" });
}

export function fetchRunDetail(runId, origin = null) {
  const qs = origin ? `?origin=${encodeURIComponent(origin)}` : "";
  const url = `/api/runs/${encodeURIComponent(runId)}${qs}`;
  return requestJson(url, { fallbackError: `Failed to load run '${runId}'` });
}

export function fetchHealth() {
  return requestJson("/api/health", { fallbackError: "Health check failed" });
}

/* ============================================================================
 * SCRATCH DDPM API (/api/ddpm)
 * ========================================================================== */

export function fetchDdpmCheckpoints() {
  return requestJson("/api/ddpm/checkpoints", {
    fallbackError: "Failed to fetch Scratch Checkpoints",
  });
}

export function runDdpmComparison({
  checkpointIds,
  seed = 42,
  ddimSteps = 50,
  gridSize = "2x2",
  captureStrip = true,
  executionTarget = "auto",
}) {
  return requestJson("/api/ddpm/compare", {
    method: "POST",
    body: {
      checkpoint_ids: checkpointIds,
      seed,
      ddim_steps: ddimSteps,
      grid_size: gridSize,
      capture_strip: captureStrip,
      execution_target: executionTarget,
    },
    fallbackError: "DDPM sampling failed",
  });
}

/* ============================================================================
 * COMPARISON API (/api/compare)
 * ========================================================================== */

/**
 * Validate and dry-run plan an N-way Comparison (returns resolved Slots & Blind assignment).
 */
export function planComparison(payload) {
  return requestJson("/api/compare/plan", {
    method: "POST",
    body: payload,
    fallbackError: "Comparison plan failed",
  });
}

/**
 * Execute a live N-way Comparison and stream NDJSON per-Slot progress events.
 */
export function streamComparisonRun(payload, { onEvent, signal } = {}) {
  return streamNdjson("/api/compare/run", payload, onEvent, {
    signal,
    fallbackError: "Comparison request failed",
  });
}

/**
 * Persist a Blind Mode winner vote, Tie, or Reveal action to manifest.json on disk.
 */
export function updateComparisonBlind(runId, payload) {
  return requestJson(`/api/compare/${encodeURIComponent(runId)}/blind`, {
    method: "POST",
    body: payload,
    fallbackError: "Failed to update Blind Mode state",
  });
}

/* ============================================================================
 * WORKER POOL API (/api/workers)
 * ========================================================================== */

export function fetchWorkers() {
  return requestJson("/api/workers", { fallbackError: "Failed to load Worker Pool" });
}

export function addWorker({ url, token, label = "", activate = false }) {
  return requestJson("/api/workers", {
    method: "POST",
    body: {
      url,
      token,
      label: label || null,
      activate: Boolean(activate),
    },
    fallbackError: "Could not add Worker",
  });
}

export function testWorker(workerId) {
  return requestJson(`/api/workers/${encodeURIComponent(workerId)}/test`, {
    method: "POST",
    fallbackError: "Worker health check failed",
  });
}

export function activateWorker(workerId) {
  return requestJson(`/api/workers/${encodeURIComponent(workerId)}/activate`, {
    method: "POST",
    fallbackError: "Could not switch active Worker",
  });
}

export function removeWorker(workerId) {
  return requestJson(`/api/workers/${encodeURIComponent(workerId)}`, {
    method: "DELETE",
    fallbackError: "Could not remove Worker",
  });
}

/* ============================================================================
 * BENCHMARK API (/api/benchmark)
 * ========================================================================== */

export function fetchBenchmarkSuites() {
  return requestJson("/api/benchmark/suites", {
    fallbackError: "Failed to load Benchmark suites",
  });
}

/**
 * Execute a quantitative CLIP Benchmark suite and stream NDJSON per-cell progress events.
 */
export function streamBenchmarkRun(payload, { onEvent, signal } = {}) {
  return streamNdjson("/api/benchmark/run", payload || {}, onEvent, {
    signal,
    fallbackError: "Benchmark request failed",
  });
}
