"""Guardrail contract tests for all Colab/Jupyter notebooks under `notebooks/`."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"

_DAEDALUS_IMPORT_RE = re.compile(
    r"(?m)^\s*(?:import\s+daedalus(?:\b|\.)|from\s+daedalus(?:\.|\s+import\b))"
)
_LITERAL_CONFIG_YAML_RE = re.compile(r"configs/[A-Za-z0-9_./-]+\.yaml")
_TEMPLATE_CONFIG_YAML_RE = re.compile(
    r"configs/[A-Za-z0-9_./-]*\{([A-Za-z_][A-Za-z0-9_]*)\}[A-Za-z0-9_./-]*\.yaml"
)
_COLAB_PARAM_CHOICES_RE = re.compile(
    r"""^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=.*?#@param\s+(\[[^\]]+\])""",
    re.MULTILINE,
)
_PLACEHOLDER_TOKEN_RE = re.compile(
    r"\b(?:TODO|FIXME|PLACEHOLDER|CHANGE_ME|REPLACE_ME|YOUR_[A-Z0-9_]+)\b"
)


def _discover_notebooks() -> list[Path]:
    return sorted(NOTEBOOKS_DIR.glob("*.ipynb"))


def _cell_source(cell: dict[str, object]) -> str:
    raw = cell.get("source", "")
    if isinstance(raw, list):
        return "".join(str(line) for line in raw)
    return str(raw)


def neutralize_ipython_magics(source: str) -> str:
    """Replace IPython shell escapes (`!`) and magics (`%`, `%%`) with valid Python `pass`."""
    lines = source.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("%%"):
            return "pass\n"
        break

    cleaned: list[str] = []
    in_magic_continuation = False
    for line in lines:
        if in_magic_continuation:
            cleaned.append("")
            in_magic_continuation = line.rstrip().endswith("\\")
            continue

        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            cleaned.append(f"{indent}pass")
            in_magic_continuation = line.rstrip().endswith("\\")
        else:
            cleaned.append(line)

    return "\n".join(cleaned) + ("\n" if cleaned else "")


def find_in_kernel_daedalus_imports(source: str) -> list[str]:
    """Return any in-kernel `import daedalus` / `from daedalus ...` statements (AST + raw scan)."""
    findings: list[str] = []
    neutralized = neutralize_ipython_magics(source)
    tree = ast.parse(neutralized)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "daedalus" or alias.name.startswith("daedalus."):
                    findings.append(f"AST import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "daedalus" or mod.startswith("daedalus."):
                findings.append(f"AST from {mod} import ...")

    for match in _DAEDALUS_IMPORT_RE.finditer(source):
        findings.append(f"raw source '{match.group(0).strip()}'")

    return findings


def extract_referenced_config_paths(notebook_text: str) -> set[str]:
    """Extract literal and Colab `@param`-interpolated `configs/*.yaml` paths."""
    paths: set[str] = set(_LITERAL_CONFIG_YAML_RE.findall(notebook_text))

    param_choices: dict[str, list[str]] = {}
    for match in _COLAB_PARAM_CHOICES_RE.finditer(notebook_text):
        var_name, raw_list = match.group(1), match.group(2)
        try:
            parsed = json.loads(raw_list)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
            param_choices[var_name] = parsed

    for match in _TEMPLATE_CONFIG_YAML_RE.finditer(notebook_text):
        template = match.group(0)
        var_name = match.group(1)
        choices = param_choices.get(var_name)
        if not choices:
            paths.add(template)
            continue
        for choice in choices:
            paths.add(template.replace(f"{{{var_name}}}", choice))

    return paths


def find_unresolved_placeholders(notebook_text: str) -> list[str]:
    """Return unresolved placeholder markers left inside notebook cells."""
    return sorted(set(_PLACEHOLDER_TOKEN_RE.findall(notebook_text)))


NOTEBOOK_PATHS = _discover_notebooks()


def test_notebooks_directory_has_notebooks() -> None:
    assert NOTEBOOK_PATHS, f"Expected at least one notebook in {NOTEBOOKS_DIR}"


@pytest.mark.parametrize("notebook_path", NOTEBOOK_PATHS, ids=lambda p: p.name)
def test_notebook_is_valid_nbformat_v4_with_cells(notebook_path: Path) -> None:
    data = json.loads(notebook_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{notebook_path.name} root must be a JSON object"
    nbformat = data.get("nbformat")
    assert isinstance(nbformat, int) and nbformat >= 4, (
        f"{notebook_path.name} must have nbformat >= 4, got {nbformat!r}"
    )
    cells = data.get("cells")
    assert isinstance(cells, list) and len(cells) > 0, (
        f"{notebook_path.name} must contain a non-empty 'cells' list"
    )


@pytest.mark.parametrize("notebook_path", NOTEBOOK_PATHS, ids=lambda p: p.name)
def test_notebook_code_cells_parse_and_avoid_in_kernel_daedalus_imports(
    notebook_path: Path,
) -> None:
    data = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [
        (idx, cell)
        for idx, cell in enumerate(data["cells"])
        if cell.get("cell_type") == "code"
    ]
    assert code_cells, f"{notebook_path.name} has no code cells"

    for cell_idx, cell in code_cells:
        source = _cell_source(cell)
        neutralized = neutralize_ipython_magics(source)
        try:
            ast.parse(neutralized, filename=f"{notebook_path.name}#cell{cell_idx}")
        except SyntaxError as exc:
            pytest.fail(
                f"{notebook_path.name} code cell #{cell_idx} failed AST parse after neutralizing "
                f"IPython magics: {exc}\n--- neutralized ---\n{neutralized}"
            )

        forbidden = find_in_kernel_daedalus_imports(source)
        assert not forbidden, (
            f"{notebook_path.name} code cell #{cell_idx} must invoke the CLI instead of "
            f"importing `daedalus` inside the notebook kernel (found: {forbidden})"
        )


@pytest.mark.parametrize("notebook_path", NOTEBOOK_PATHS, ids=lambda p: p.name)
def test_notebook_referenced_config_paths_exist_on_disk(notebook_path: Path) -> None:
    data = json.loads(notebook_path.read_text(encoding="utf-8"))
    all_source = "\n".join(_cell_source(cell) for cell in data["cells"])
    referenced = extract_referenced_config_paths(all_source)

    missing = [rel for rel in sorted(referenced) if not (REPO_ROOT / rel).is_file()]
    assert not missing, (
        f"{notebook_path.name} references non-existent config files: {missing}"
    )


@pytest.mark.parametrize("notebook_path", NOTEBOOK_PATHS, ids=lambda p: p.name)
def test_notebook_has_no_unresolved_placeholders(notebook_path: Path) -> None:
    data = json.loads(notebook_path.read_text(encoding="utf-8"))
    all_source = "\n".join(_cell_source(cell) for cell in data["cells"])
    found = find_unresolved_placeholders(all_source)
    assert not found, f"{notebook_path.name} contains unresolved placeholders: {found}"


def test_notebook_guardrail_helpers_catch_in_kernel_imports_and_multiline_magics() -> None:
    sample_magic = (
        'if True:\n'
        '    !daedalus lora centroid --dataset-id foo \\\n'
        '        --output bar.json\n'
    )
    ast.parse(neutralize_ipython_magics(sample_magic))

    assert find_in_kernel_daedalus_imports("import daedalus\n")
    assert find_in_kernel_daedalus_imports("from daedalus.lora import trainer\n")
    assert not find_in_kernel_daedalus_imports(
        "!daedalus validate --registry configs/registry.yaml"
    )
    assert extract_referenced_config_paths("configs/lora_{MISSING_VAR}.yaml") == {
        "configs/lora_{MISSING_VAR}.yaml"
    }
    assert find_unresolved_placeholders("# TODO replace YOUR_TOKEN_HERE") == [
        "TODO",
        "YOUR_TOKEN_HERE",
    ]
