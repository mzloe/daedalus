"""Fast AST-based import-boundary and legacy-module contract tests for `src/daedalus/`."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
DAEDALUS_ROOT = SRC_ROOT / "daedalus"

WORKERS_LOGIC_MODULES = (
    "daedalus.workers.records",
    "daedalus.workers.codec",
    "daedalus.workers.pool",
)
WORKERS_LOGIC_FORBIDDEN = (
    "daedalus.workers.store",
    "daedalus.workers.gpu_cache",
    "daedalus.workers.runtime",
    "daedalus.workers.execution",
    "daedalus.ui",
    "daedalus.cli",
    "daedalus.inference",
    "daedalus.evaluation",
    "daedalus.ddpm",
    "daedalus.lora",
    "daedalus.registry",
    "daedalus.runs",
)
WORKERS_LOGIC_EXACT_FORBIDDEN = (
    "daedalus.workers",
    "daedalus.workers.*",
    "daedalus.workers.WorkerPoolStore",
    "daedalus.workers.GpuBackendCache",
)
CORE_DOMAIN_MODULES = (
    "daedalus.registry",
    "daedalus.runs",
    "daedalus.ddpm",
    "daedalus.lora",
    "daedalus.inference",
    "daedalus.evaluation",
    "daedalus.workers",
)
DELETED_LEGACY_MODULES = (
    "daedalus.ddpm.routing",
    "daedalus.ddpm.remote",
    "daedalus.ddpm.worker_io",
    "daedalus.inference.worker",
    "daedalus.inference.remote",
)


@dataclass(frozen=True)
class ImportRef:
    """One resolved import edge extracted from a Python module AST."""

    source_module: str
    target_module: str
    lineno: int


def _is_type_checking_guard(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _resolve_from_targets(
    node: ast.ImportFrom,
    *,
    package_parts: tuple[str, ...],
) -> list[str]:
    if node.level > 0:
        up = node.level - 1
        if up == 0:
            anchor = package_parts
        elif up < len(package_parts):
            anchor = package_parts[:-up]
        else:
            anchor = ()
        base = ".".join((*anchor, node.module)) if node.module else ".".join(anchor)
    else:
        base = node.module or ""

    targets: list[str] = []
    if base:
        targets.append(base)
    for alias in node.names:
        targets.append(f"{base}.{alias.name}" if base else alias.name)
    return targets


class _ImportVisitor(ast.NodeVisitor):
    def __init__(
        self,
        source_module: str,
        package_parts: tuple[str, ...],
        *,
        skip_type_checking: bool = True,
    ) -> None:
        self._source_module = source_module
        self._package_parts = package_parts
        self._skip_type_checking = skip_type_checking
        self.imports: list[ImportRef] = []

    def visit_If(self, node: ast.If) -> None:
        if self._skip_type_checking and _is_type_checking_guard(node.test):
            for stmt in node.orelse:
                self.visit(stmt)
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.append(
                ImportRef(
                    source_module=self._source_module,
                    target_module=alias.name,
                    lineno=node.lineno,
                )
            )

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for target in _resolve_from_targets(node, package_parts=self._package_parts):
            self.imports.append(
                ImportRef(
                    source_module=self._source_module,
                    target_module=target,
                    lineno=node.lineno,
                )
            )


def module_name_for_path(py_path: Path, src_root: Path = SRC_ROOT) -> tuple[str, bool]:
    """Return `(dotted_module_name, is_package_init)` for a `.py` file under `src_root`."""
    rel = py_path.relative_to(src_root)
    if py_path.name == "__init__.py":
        return ".".join(rel.parent.parts), True
    return ".".join(rel.with_suffix("").parts), False


def extract_imports(
    source_text: str,
    module_name: str,
    *,
    is_package_init: bool = False,
    skip_type_checking: bool = True,
) -> list[ImportRef]:
    """Extract all `Import`/`ImportFrom` edges (including lazy function-body imports)."""
    parts = tuple(module_name.split("."))
    package_parts = parts if is_package_init else parts[:-1]
    tree = ast.parse(source_text, filename=module_name)
    visitor = _ImportVisitor(
        module_name,
        package_parts,
        skip_type_checking=skip_type_checking,
    )
    visitor.visit(tree)
    return visitor.imports


def matches_module_prefix(module_name: str, prefix: str) -> bool:
    """Return True when `module_name` equals `prefix` or is a submodule beneath it."""
    return module_name == prefix or module_name.startswith(f"{prefix}.")


def collect_runtime_imports(
    package_root: Path = DAEDALUS_ROOT,
    *,
    src_root: Path = SRC_ROOT,
) -> dict[str, list[ImportRef]]:
    """Parse every `.py` file under `package_root` and collect runtime import edges."""
    collected: dict[str, list[ImportRef]] = {}
    for py_path in sorted(package_root.rglob("*.py")):
        module_name, is_pkg_init = module_name_for_path(py_path, src_root)
        source_text = py_path.read_text(encoding="utf-8")
        collected[module_name] = extract_imports(
            source_text,
            module_name,
            is_package_init=is_pkg_init,
            skip_type_checking=True,
        )
    return collected


def find_forbidden_imports(
    module_imports: dict[str, list[ImportRef]],
    *,
    source_prefixes: tuple[str, ...],
    forbidden_prefixes: tuple[str, ...],
    exact_forbidden: tuple[str, ...] = (),
) -> list[str]:
    """Return human-readable violation strings for any disallowed runtime import edge."""
    violations: list[str] = []
    seen: set[tuple[str, int, str]] = set()
    for source_module, refs in sorted(module_imports.items()):
        if not any(matches_module_prefix(source_module, sp) for sp in source_prefixes):
            continue
        for ref in refs:
            matched_forbidden = next(
                (fp for fp in forbidden_prefixes if matches_module_prefix(ref.target_module, fp)),
                None,
            )
            if matched_forbidden is None and ref.target_module in exact_forbidden:
                matched_forbidden = ref.target_module
            if matched_forbidden is None:
                continue
            key = (source_module, ref.lineno, matched_forbidden)
            if key in seen:
                continue
            seen.add(key)
            violations.append(
                f"{source_module}:{ref.lineno} imports forbidden '{ref.target_module}'"
            )
    return violations


def find_legacy_module_references(
    src_root: Path,
    legacy_modules: tuple[str, ...],
) -> list[str]:
    """Return any AST import or text reference to deleted legacy modules under `src_root`."""
    findings: list[str] = []
    seen: set[tuple[str, int, str]] = set()
    for py_path in sorted(src_root.rglob("*.py")):
        rel_path = py_path.relative_to(src_root).as_posix()
        source_text = py_path.read_text(encoding="utf-8")
        module_name, is_pkg_init = module_name_for_path(py_path, src_root)

        for ref in extract_imports(
            source_text,
            module_name,
            is_package_init=is_pkg_init,
            skip_type_checking=False,
        ):
            for legacy in legacy_modules:
                if matches_module_prefix(ref.target_module, legacy):
                    key = (rel_path, ref.lineno, legacy)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            f"{rel_path}:{ref.lineno} imports deleted legacy module '{legacy}'"
                        )

        legacy_patterns = [
            (legacy, re.compile(rf"(?<![\w.]){re.escape(legacy)}(?!\w)"))
            for legacy in legacy_modules
        ]
        for lineno, line in enumerate(source_text.splitlines(), start=1):
            for legacy, pattern in legacy_patterns:
                if pattern.search(line):
                    key = (rel_path, lineno, legacy)
                    if key not in seen:
                        seen.add(key)
                        findings.append(
                            f"{rel_path}:{lineno} references deleted legacy module '{legacy}'"
                        )
    return findings


def test_workers_pure_logic_never_imports_state_or_outer_domains() -> None:
    module_imports = collect_runtime_imports()
    for required in WORKERS_LOGIC_MODULES:
        assert required in module_imports, f"Expected module {required} under {DAEDALUS_ROOT}"

    violations = find_forbidden_imports(
        module_imports,
        source_prefixes=WORKERS_LOGIC_MODULES,
        forbidden_prefixes=WORKERS_LOGIC_FORBIDDEN,
        exact_forbidden=WORKERS_LOGIC_EXACT_FORBIDDEN,
    )
    assert not violations, (
        "ADR-0001 one-way state -> logic boundary violated in daedalus.workers:\n"
        + "\n".join(violations)
    )


def test_core_domain_modules_never_import_ui_or_cli() -> None:
    module_imports = collect_runtime_imports()
    for prefix in CORE_DOMAIN_MODULES:
        assert any(matches_module_prefix(mod, prefix) for mod in module_imports), (
            f"Expected at least one parsed module matching '{prefix}'"
        )
    violations = find_forbidden_imports(
        module_imports,
        source_prefixes=CORE_DOMAIN_MODULES,
        forbidden_prefixes=("daedalus.ui", "daedalus.cli"),
    )
    assert not violations, (
        "Core domain modules must not import daedalus.ui or daedalus.cli:\n"
        + "\n".join(violations)
    )


def test_ddpm_router_never_imports_evaluation_or_inference() -> None:
    module_imports = collect_runtime_imports()
    assert "daedalus.ui.routers.ddpm" in module_imports

    violations = find_forbidden_imports(
        module_imports,
        source_prefixes=("daedalus.ui.routers.ddpm",),
        forbidden_prefixes=("daedalus.evaluation", "daedalus.inference"),
    )
    assert not violations, (
        "daedalus.ui.routers.ddpm must not import daedalus.evaluation or daedalus.inference:\n"
        + "\n".join(violations)
    )


def test_src_has_no_references_to_deleted_legacy_modules() -> None:
    findings = find_legacy_module_references(SRC_ROOT, DELETED_LEGACY_MODULES)
    assert not findings, (
        "Found references to deleted legacy modules under src/:\n" + "\n".join(findings)
    )


def test_ast_import_checker_catches_top_level_and_lazy_imports_and_allows_type_checking() -> None:
    sample_source = """\
from __future__ import annotations

import typing
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daedalus.workers.store import WorkerPoolStore

if typing.TYPE_CHECKING:
    import daedalus.ui

import daedalus.ui.app
from . import gpu_cache


def lazy_sync_helper() -> None:
    from daedalus.workers.store import WorkerPoolStore
    _ = WorkerPoolStore


async def lazy_async_helper() -> None:
    import daedalus.ddpm
    _ = daedalus.ddpm


def package_reexport_bypasses() -> None:
    from daedalus.workers import WorkerPoolStore
    from . import GpuBackendCache
    import daedalus.workers
    _ = (WorkerPoolStore, GpuBackendCache, daedalus.workers)
"""
    refs = extract_imports(sample_source, "daedalus.workers.pool")
    violations = find_forbidden_imports(
        {"daedalus.workers.pool": refs},
        source_prefixes=WORKERS_LOGIC_MODULES,
        forbidden_prefixes=WORKERS_LOGIC_FORBIDDEN,
        exact_forbidden=WORKERS_LOGIC_EXACT_FORBIDDEN,
    )
    assert violations == [
        "daedalus.workers.pool:12 imports forbidden 'daedalus.ui.app'",
        "daedalus.workers.pool:13 imports forbidden 'daedalus.workers'",
        "daedalus.workers.pool:13 imports forbidden 'daedalus.workers.gpu_cache'",
        "daedalus.workers.pool:17 imports forbidden 'daedalus.workers.store'",
        "daedalus.workers.pool:22 imports forbidden 'daedalus.ddpm'",
        "daedalus.workers.pool:27 imports forbidden 'daedalus.workers'",
        "daedalus.workers.pool:27 imports forbidden 'daedalus.workers.WorkerPoolStore'",
        "daedalus.workers.pool:28 imports forbidden 'daedalus.workers'",
        "daedalus.workers.pool:28 imports forbidden 'daedalus.workers.GpuBackendCache'",
        "daedalus.workers.pool:29 imports forbidden 'daedalus.workers'",
    ]

    allowed_source = """\
from daedalus.workers.records import WorkerEndpoint
from .records import WorkerHealth
"""
    allowed_refs = extract_imports(allowed_source, "daedalus.workers.pool")
    assert (
        find_forbidden_imports(
            {"daedalus.workers.pool": allowed_refs},
            source_prefixes=WORKERS_LOGIC_MODULES,
            forbidden_prefixes=WORKERS_LOGIC_FORBIDDEN,
            exact_forbidden=WORKERS_LOGIC_EXACT_FORBIDDEN,
        )
        == []
    )
