# Functional core inside vertical domain modules

We organize `src/daedalus/` into vertical deep domain modules (`registry`, `ddpm`, `lora`, `inference`, `evaluation`, `runs`, `ui`) rather than splitting top-level directories into `logic/` vs `state/` or separating `backend/` from `training/`. Inside each module, immutable data records (`@dataclass(frozen=True)`) and pure functions are kept strictly separate from thin, explicit stateful adapters (`nn.Module`, loaded GPU diffusion pipelines, storage I/O, and FastAPI UI routers and static assets), with no inheritance hierarchies beyond PyTorch's `nn.Module` and no shallow Manager/Service/Factory wrapper classes. PyTorch `Dataset` subclasses and thin domain exception subclasses (e.g., `ConfigValidationError`, `InferenceError`, `EvaluationError`) are permitted idioms alongside `nn.Module`.

## Considered Options

- **Top-level `logic/` vs `state/` split**: Separates data from behavior cleanly, but scatters every domain concept across multiple directories, hurting locality and navigability.
- **Classic OOP / `backend/` + `frontend/` + `training/` split**: Familiar structure, but splits Stage 1 DDPM across training and inference folders and encourages mutable stateful classes that are hard to test without mocks.

## Consequences

- Each domain concept lives in one directory with high locality and a small public interface.
- Pure data and functions are directly unit-testable at module seams with zero mocking; stateful hardware/IO code is isolated behind replaceable adapters.
