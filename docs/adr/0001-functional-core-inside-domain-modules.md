# Functional core inside vertical domain modules

We organize `src/daedalus/` into vertical deep domain modules (`registry`, `ddpm`, `lora`, `inference`, `evaluation`, `runs`, `workers`, `ui`) rather than splitting top-level directories into `logic/` vs `state/` or separating `backend/` from `training/`. Inside each module, immutable data records (`@dataclass(frozen=True)`) and pure functions are kept strictly separate from thin, explicit stateful adapters (`nn.Module`, loaded GPU diffusion pipelines, storage I/O, and FastAPI UI routers and static assets), with no inheritance hierarchies beyond PyTorch's `nn.Module` and no shallow Manager/Service/Factory wrapper classes. PyTorch `Dataset` subclasses and thin domain exception subclasses (e.g., `ConfigValidationError`, `InferenceError`, `EvaluationError`, `WorkerPoolExhaustedError`) are permitted idioms alongside `nn.Module`.

The `workers` module enforces a strict one-way `state → logic` boundary for cross-domain remote **Worker** execution, multi-domain **Worker** HTTP runtime assembly, and local GPU VRAM caching: frozen records (`records.py`), pure stateless pool/failover/probe functions (`pool.py`, taking an explicit `httpx.Client` handle rather than speculative transport protocols), and shared PNG codecs (`codec.py`) contain zero mutable state and never import state holders; thin lock-wrapped holders (`WorkerPoolStore` in `store.py` and `GpuBackendCache` in `gpu_cache.py`), the authenticated **Worker** FastAPI runtime (`runtime.py`), and unified Studio/CLI execution resolution (`execution.py`) call into the pure logic modules and are shared directly across `inference`, `evaluation`, `ddpm`, `ui`, and `cli` without private pool copies or sync closures.

## Considered Options

- **Top-level `logic/` vs `state/` split**: Separates data from behavior cleanly, but scatters every domain concept across multiple directories, hurting locality and navigability.
- **Classic OOP / `backend/` + `frontend/` + `training/` split**: Familiar structure, but splits Stage 1 DDPM across training and inference folders and encourages mutable stateful classes that are hard to test without mocks.

## Consequences

- Each domain concept lives in one directory with high locality and a small public interface.
- Pure data and functions are directly unit-testable at module seams with zero mocking; stateful hardware/IO code is isolated behind replaceable adapters.
