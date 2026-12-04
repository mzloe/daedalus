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
    }),
  });
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = payload.detail || `DDPM sampling failed (${res.status})`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return payload;
}
