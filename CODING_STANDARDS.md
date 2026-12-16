# Daedalus Coding Standards (Review Guide)

Consult this file **during code review only**. Mechanical style, imports, lint rules, strict typing, and test execution are enforced by `./scripts/check.sh` (`ruff`, `mypy`, `pytest`, `daedalus validate`); every standard below is a human/reviewer judgement call.

## 1. Boundary Discipline & `state → logic` Separation ([ADR-0001](docs/adr/0001-functional-core-inside-domain-modules.md))

- Parse, validate, and narrow untrusted inputs at system boundaries (CLI args, YAML configs, HTTP **Worker** payloads, FastAPI routers); inside domain modules, trust frozen `@dataclass(frozen=True)` records instead of re-validating.
- Keep dependencies strictly one-way from thin state holders into stateless logic functions; pass open handles (`httpx.Client`, `Path`, loaded pipelines) explicitly as arguments rather than hiding them on wrapper objects.
- Reject shallow `Manager`, `Service`, `Coordinator`, or `Factory` wrapper classes and speculative internal interfaces that exist only for mocking.
- Reject type-erasing escape hatches (`Sequence[object]` / `dict[str, Any]` paired with `cast(...)`) when a narrowed domain union or frozen record models the data cleanly.
- Keep read-only probes (`GET`, dry-run `/plan`) side-effect-free with zero cache mutation or VRAM eviction; evict lazily right before execution.
- After long-running I/O (HTTP **Worker** calls), commit targeted deltas under lock onto live state rather than writing back a pre-request snapshot.
- Serialize every unloadable GPU adapter/scorer with a lock across load, execute, and unload, and isolate per-request event sinks on concurrent streams.

## 2. Partial-Failure & Error-Preservation Semantics ([ADR-0003](docs/adr/0003-per-slot-http-worker-pool-over-quick-tunnels.md))

- Never swallow partial-save errors or silently drop completed **Slots** / **Benchmark** cells when a **Worker** fails or the pool exhausts mid-run; surface both the preserved **Run** artifact and the underlying failure reason.
- When applying partial config or request overrides, merge onto existing defaults/state rather than wholesale-replacing sibling fields.
- Use `zip(..., strict=True)` for parallel sequences; reject `strict=False` unless intentional truncation is explicitly documented and tested.

## 3. Colab T4 GPU & Subprocess Hygiene

- Cast trainable PEFT **Style Adapter** (LoRA) parameters to `float32` before pairing with `torch.amp.GradScaler` so mixed-precision unscaling succeeds on Colab T4 GPUs.
- When launching child processes with captured `stdout`/`stderr`, drain pipes continuously (or stream directly) rather than letting OS pipe buffers fill and deadlock.
- Flush training and long-running CLI progress lines explicitly (`flush=True`) so notebook and remote logs update live.

## 4. Domain Vocabulary ([GLOSSARY.md](GLOSSARY.md))

- Use canonical terms across UI copy, CLI output, error messages, and docs: **Base Model**, **Style Adapter**, **Scratch Checkpoint**, **Noise Schedule**, **Slot**, **Comparison**, **Benchmark**, **Run**, **Worker**.
- Flag glossary-avoided synonyms (`grid`, `battle`, `eval`, `job`, `session`, `server`, `tunnel`, or `Colab` when referring to a generic **Worker**).

## 5. Experience-First Studio UI & Modularity ([ADR-0004](docs/adr/0004-studio-ui-layout-and-blind-mode.md))

- Every visible control must earn its place; tuck secondary generation knobs behind progressive disclosure (`Parameters` popovers) rather than cluttering the canvas.
- Guard invalid or unavailable actions inline before submitting requests that would fail with raw HTTP `400`/`503` responses, and clear stale error banners immediately when the user recovers or switches context.
- Confirm visual polish, readable contrast, natural image framing, and zero clipping at both `1024×768` and `1440×900` against [docs/design/studio-ui-reference.md](docs/design/studio-ui-reference.md).
- Keep new Studio frontend features modular in dedicated ES modules or scoped CSS files under `src/daedalus/ui/static/css/` rather than growing per-workspace JS monoliths.

## 6. Honest Evidence & Doc Hygiene

- Verification reports must list every command run and its actual exit code, including non-zero exits encountered and resolved along the way; never report a proxy ("compiles" or unit tests alone) as end-to-end proof.
- Keep `README.md` focused on the user-facing product: no PR numbers, commit SHAs, ticket IDs, or self-referential meta-claims (e.g., "fun to read").
