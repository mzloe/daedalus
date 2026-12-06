"""Fast zero-npm-build static checks for `src/daedalus/ui/static/`."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "src" / "daedalus" / "ui" / "static"
JS_DIR = STATIC_DIR / "js"
STYLES_CSS_PATH = STATIC_DIR / "styles.css"
INDEX_HTML_PATH = STATIC_DIR / "index.html"

_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_DECL_RE = re.compile(r"(--[A-Za-z0-9_-]+)\s*:")
_CSS_VAR_REF_RE = re.compile(r"var\(\s*(--[A-Za-z0-9_-]+)")
_JS_SET_PROPERTY_RE = re.compile(r"""setProperty\(\s*["'](--[A-Za-z0-9_-]+)["']""")

_HTML_ID_RE = re.compile(r"""\bid\s*=\s*["']([A-Za-z0-9_:-]+)["']""")
_JS_GET_ELEMENT_BY_ID_RE = re.compile(
    r"""document\.getElementById\(\s*["']([^"']+)["']\s*\)"""
)
_JS_SET_ID_ATTR_RE = re.compile(
    r"""setAttribute\(\s*["']id["']\s*,\s*["']([^"']+)["']\s*\)"""
)
_JS_ASSIGN_ID_RE = re.compile(r"""\.id\s*=\s*["']([A-Za-z0-9_:-]+)["']""")


def _discover_js_files() -> list[Path]:
    return sorted(JS_DIR.glob("*.js"))


def find_undefined_css_variables(
    css_text: str,
    *,
    extra_declared_sources: list[str] | None = None,
) -> set[str]:
    """Return every `var(--token)` referenced in `css_text` without a matching `--token:`."""
    stripped_css = _CSS_COMMENT_RE.sub("", css_text)
    declared = set(_CSS_DECL_RE.findall(stripped_css))
    for source in extra_declared_sources or ():
        declared.update(_CSS_DECL_RE.findall(source))
        declared.update(_JS_SET_PROPERTY_RE.findall(source))

    used = set(_CSS_VAR_REF_RE.findall(stripped_css))
    return used - declared


def find_missing_static_dom_ids(
    html_text: str,
    js_sources: dict[str, str],
) -> dict[str, list[str]]:
    """Return static `document.getElementById('...')` IDs missing from HTML and JS templates."""
    known_ids: set[str] = set(_HTML_ID_RE.findall(html_text))
    for js_text in js_sources.values():
        known_ids.update(_HTML_ID_RE.findall(js_text))
        known_ids.update(_JS_SET_ID_ATTR_RE.findall(js_text))
        known_ids.update(_JS_ASSIGN_ID_RE.findall(js_text))

    missing: dict[str, list[str]] = {}
    for filename, js_text in sorted(js_sources.items()):
        for match in _JS_GET_ELEMENT_BY_ID_RE.finditer(js_text):
            element_id = match.group(1)
            if element_id not in known_ids:
                missing.setdefault(element_id, []).append(filename)
    return missing


JS_FILES = _discover_js_files()


def test_ui_static_js_directory_has_files() -> None:
    assert JS_FILES, f"Expected JS modules under {JS_DIR}"


@pytest.mark.parametrize("js_path", JS_FILES, ids=lambda p: p.name)
def test_ui_js_file_passes_node_syntax_check(js_path: Path) -> None:
    result = subprocess.run(
        ["node", "--check", str(js_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"`node --check {js_path.name}` failed (exit {result.returncode}):\n"
        f"{result.stderr or result.stdout}"
    )


def test_styles_css_has_no_undefined_css_variables() -> None:
    css_text = STYLES_CSS_PATH.read_text(encoding="utf-8")
    extra_sources = [INDEX_HTML_PATH.read_text(encoding="utf-8")] + [
        path.read_text(encoding="utf-8") for path in JS_FILES
    ]
    undefined = find_undefined_css_variables(css_text, extra_declared_sources=extra_sources)
    assert not undefined, (
        f"Undefined CSS custom properties referenced in {STYLES_CSS_PATH.name}: "
        f"{sorted(undefined)}"
    )


def test_static_js_get_element_by_id_calls_resolve() -> None:
    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    js_sources = {path.name: path.read_text(encoding="utf-8") for path in JS_FILES}
    missing = find_missing_static_dom_ids(html_text, js_sources)
    assert not missing, (
        "Static document.getElementById(...) targets not found in index.html or JS templates: "
        f"{missing}"
    )


def test_frontend_static_checkers_catch_undefined_tokens_and_missing_ids() -> None:
    bad_css = ":root { --accent: #3366ff; }\n.badge { color: var(--status-green); }\n"
    assert find_undefined_css_variables(bad_css) == {"--status-green"}

    bad_missing = find_missing_static_dom_ids(
        '<div id="existing-id"></div>',
        {"demo.js": 'document.getElementById("existing-id"); document.getElementById("ghost-id");'},
    )
    assert bad_missing == {"ghost-id": ["demo.js"]}
