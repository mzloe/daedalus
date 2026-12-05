/**
 * Thin fetch client for the Daedalus Studio FastAPI backend.
 */

export async function fetchBootstrap() {
  const res = await fetch("/api/bootstrap", { headers: { Accept: "application/json" } });
  if (!res.ok) {
    throw new Error(`Bootstrap request failed (${res.status})`);
  }
  return res.json();
}

export async function fetchRuns({ origin = "all", kind = "all", search = "" } = {}) {
  const params = new URLSearchParams();
  if (origin && origin !== "all") params.set("origin", origin);
  if (kind && kind !== "all") params.set("kind", kind);
  if (search && search.trim()) params.set("search", search.trim());
  const qs = params.toString();
  const url = qs ? `/api/runs?${qs}` : "/api/runs";
  const res = await fetch(url, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    throw new Error(`Failed to fetch runs (${res.status})`);
  }
  return res.json();
}

export async function fetchRunDetail(runId, origin = null) {
  const qs = origin ? `?origin=${encodeURIComponent(origin)}` : "";
  const url = `/api/runs/${encodeURIComponent(runId)}${qs}`;
  const res = await fetch(url, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    throw new Error(`Failed to load run '${runId}' (${res.status})`);
  }
  return res.json();
}

export async function fetchHealth() {
  const res = await fetch("/api/health", { headers: { Accept: "application/json" } });
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return res.json();
}

async function _readErrorDetail(res, fallback) {
  try {
    const data = await res.json();
    if (data && typeof data.detail === "string" && data.detail.trim()) {
      return data.detail.trim();
    }
  } catch {
    // Fall back to plain text / status
  }
  return `${fallback} (${res.status})`;
}

export async function fetchDdpmCheckpoints() {
  const res = await fetch("/api/ddpm/checkpoints", { headers: { Accept: "application/json" } });
  if (!res.ok) {
    throw new Error(`Failed to fetch Scratch Checkpoints (${res.status})`);
  }
  return res.json();
}

export async function runDdpmComparison({
  checkpointIds,
  seed = 42,
  ddimSteps = 50,
  gridSize = "2x2",
  captureStrip = true,
  executionTarget = "auto",
}) {
  const res = await fetch("/api/ddpm/compare", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({
      checkpoint_ids: checkpointIds,
      seed,
      ddim_steps: ddimSteps,
      grid_size: gridSize,
      capture_strip: captureStrip,
      execution_target: executionTarget,
    }),
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = payload.detail || `DDPM sampling failed (${res.status})`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return payload;
}

/**
 * Execute a live N-way Comparison and stream NDJSON per-Slot progress events.
 */
export async function streamComparisonRun(payload, { onEvent, signal } = {}) {
  const res = await fetch("/api/compare/run", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/x-ndjson",
    },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok) {
    const detail = await _readErrorDetail(res, "Comparison request failed");
    const err = new Error(detail);
    err.status = res.status;
    err.detail = detail;
    throw err;
  }

  if (!res.body) {
    const text = await res.text();
    for (const line of text.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      if (onEvent) onEvent(JSON.parse(trimmed));
    }
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newlineIdx = buffer.indexOf("\n");
    while (newlineIdx !== -1) {
      const line = buffer.slice(0, newlineIdx).trim();
      buffer = buffer.slice(newlineIdx + 1);
      if (line && onEvent) {
        onEvent(JSON.parse(line));
      }
      newlineIdx = buffer.indexOf("\n");
    }
  }

  const trailing = buffer.trim();
  if (trailing && onEvent) {
    onEvent(JSON.parse(trailing));
  }
}

/**
 * Persist a Blind Mode winner vote, Tie, or Reveal action to manifest.json on disk.
 */
export async function updateComparisonBlind(runId, payload) {
  const res = await fetch(`/api/compare/${encodeURIComponent(runId)}/blind`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const detail = await _readErrorDetail(res, "Failed to update Blind Mode state");
    const err = new Error(detail);
    err.status = res.status;
    err.detail = detail;
    throw err;
  }
  return res.json();
}

/* ============================================================================
 * WORKER POOL API (/api/workers)
 * ========================================================================== */

export async function fetchWorkers() {
  const res = await fetch("/api/workers", { headers: { Accept: "application/json" } });
  if (!res.ok) {
    const detail = await _readErrorDetail(res, "Failed to load Worker Pool");
    throw new Error(detail);
  }
  return res.json();
}

export async function addWorker({ url, token, label = "", activate = false }) {
  const res = await fetch("/api/workers", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify({
      url,
      token,
      label: label || null,
      activate: Boolean(activate),
    }),
  });
  if (!res.ok) {
    const detail = await _readErrorDetail(res, "Could not add Worker");
    const err = new Error(detail);
    err.status = res.status;
    err.detail = detail;
    throw err;
  }
  return res.json();
}

export async function testWorker(workerId) {
  const res = await fetch(`/api/workers/${encodeURIComponent(workerId)}/test`, {
    method: "POST",
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    const detail = await _readErrorDetail(res, "Worker health check failed");
    const err = new Error(detail);
    err.status = res.status;
    err.detail = detail;
    throw err;
  }
  return res.json();
}

export async function activateWorker(workerId) {
  const res = await fetch(`/api/workers/${encodeURIComponent(workerId)}/activate`, {
    method: "POST",
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    const detail = await _readErrorDetail(res, "Could not switch active Worker");
    const err = new Error(detail);
    err.status = res.status;
    err.detail = detail;
    throw err;
  }
  return res.json();
}

export async function removeWorker(workerId) {
  const res = await fetch(`/api/workers/${encodeURIComponent(workerId)}`, {
    method: "DELETE",
    headers: { Accept: "application/json" },
  });
  if (!res.ok) {
    const detail = await _readErrorDetail(res, "Could not remove Worker");
    const err = new Error(detail);
    err.status = res.status;
    err.detail = detail;
    throw err;
  }
  return res.json();
}

/* ============================================================================
 * BENCHMARK API (/api/benchmark)
 * ========================================================================== */

export async function fetchBenchmarkSuites() {
  const res = await fetch("/api/benchmark/suites", { headers: { Accept: "application/json" } });
  if (!res.ok) {
    const detail = await _readErrorDetail(res, "Failed to load Benchmark suites");
    throw new Error(detail);
  }
  return res.json();
}

/**
 * Execute a quantitative CLIP Benchmark suite and stream NDJSON per-cell progress events.
 */
export async function streamBenchmarkRun(payload, { onEvent, signal } = {}) {
  const res = await fetch("/api/benchmark/run", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/x-ndjson",
    },
    body: JSON.stringify(payload || {}),
    signal,
  });

  if (!res.ok) {
    const detail = await _readErrorDetail(res, "Benchmark request failed");
    const err = new Error(detail);
    err.status = res.status;
    err.detail = detail;
    throw err;
  }

  if (!res.body) {
    const text = await res.text();
    for (const line of text.split("\n")) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      if (onEvent) onEvent(JSON.parse(trimmed));
    }
    return;
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newlineIdx = buffer.indexOf("\n");
    while (newlineIdx !== -1) {
      const line = buffer.slice(0, newlineIdx).trim();
      buffer = buffer.slice(newlineIdx + 1);
      if (line && onEvent) {
        onEvent(JSON.parse(line));
      }
      newlineIdx = buffer.indexOf("\n");
    }
  }

  const trailing = buffer.trim();
  if (trailing && onEvent) {
    onEvent(JSON.parse(trailing));
  }
}
