"""Fast zero-npm-build static checks for `src/daedalus/ui/static/`."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_DIR = REPO_ROOT / "src" / "daedalus" / "ui" / "static"
JS_DIR = STATIC_DIR / "js"
CSS_DIR = STATIC_DIR / "css"
STYLES_CSS_PATH = STATIC_DIR / "styles.css"
INDEX_HTML_PATH = STATIC_DIR / "index.html"

EXPECTED_CSS_MODULES = (
    "tokens.css",
    "shell.css",
    "controls.css",
    "generate.css",
    "compare.css",
    "gallery.css",
    "benchmark.css",
    "ddpm.css",
    "modals.css",
)

_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)
_CSS_DECL_RE = re.compile(r"(--[A-Za-z0-9_-]+)\s*:")
_CSS_VAR_REF_RE = re.compile(r"var\(\s*(--[A-Za-z0-9_-]+)")
_JS_SET_PROPERTY_RE = re.compile(r"""setProperty\(\s*["'](--[A-Za-z0-9_-]+)["']""")

_HTML_ID_RE = re.compile(r"""\bid\s*=\s*["']([A-Za-z0-9_:-]+)["']""")
_JS_GET_ELEMENT_BY_ID_RE = re.compile(
    r"""document\.getElementById\(\s*["']([^"']+)["']\s*\)"""
)
_JS_QUERY_SELECTOR_RE = re.compile(
    r"""\.querySelector(?:All)?\(\s*["']([^"']+)["']\s*\)"""
)
_SELECTOR_ID_RE = re.compile(r"""#([A-Za-z][A-Za-z0-9_:-]*)""")
_JS_SET_ID_ATTR_RE = re.compile(
    r"""setAttribute\(\s*["']id["']\s*,\s*["']([^"']+)["']\s*\)"""
)
_JS_ASSIGN_ID_RE = re.compile(r"""\.id\s*=\s*["']([A-Za-z0-9_:-]+)["']""")
_HTML_ASSET_ATTR_RE = re.compile(r"""\b(?:src|href)\s*=\s*["']([^"']+)["']""")
_CSS_URL_RE = re.compile(r"""url\(\s*["']?([^"')]+?)["']?\s*\)""")
_CSS_TRANSITION_ALL_RE = re.compile(r"""\btransition\s*:\s*[^;{}]*\ball\b""", re.IGNORECASE)
_JS_DEBUG_LOG_RE = re.compile(r"""\bconsole\.(?:log|debug)\s*\(""")


def _discover_js_files() -> list[Path]:
    return sorted(JS_DIR.glob("*.js"))


def _discover_css_files() -> list[Path]:
    return [STYLES_CSS_PATH, *sorted(CSS_DIR.glob("*.css"))]


def _read_all_css_text() -> str:
    return "\n".join(path.read_text(encoding="utf-8") for path in _discover_css_files())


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
    """Return static `#id` targets from `getElementById` / `querySelector*` missing from HTML/JS."""
    known_ids: set[str] = set(_HTML_ID_RE.findall(html_text))
    for js_text in js_sources.values():
        known_ids.update(_HTML_ID_RE.findall(js_text))
        known_ids.update(_JS_SET_ID_ATTR_RE.findall(js_text))
        known_ids.update(_JS_ASSIGN_ID_RE.findall(js_text))

    missing: dict[str, list[str]] = {}
    for filename, js_text in sorted(js_sources.items()):
        referenced_ids: list[str] = [
            match.group(1) for match in _JS_GET_ELEMENT_BY_ID_RE.finditer(js_text)
        ]
        for selector_match in _JS_QUERY_SELECTOR_RE.finditer(js_text):
            referenced_ids.extend(_SELECTOR_ID_RE.findall(selector_match.group(1)))

        for element_id in referenced_ids:
            if element_id not in known_ids:
                missing.setdefault(element_id, []).append(filename)
    return missing


def find_broken_static_asset_refs(
    html_text: str,
    css_text: str,
    static_dir: Path,
) -> list[str]:
    """Return local `/static/...` or relative asset refs in HTML/CSS that do not exist on disk."""
    broken: list[str] = []
    candidates = _HTML_ASSET_ATTR_RE.findall(html_text) + _CSS_URL_RE.findall(
        _CSS_COMMENT_RE.sub("", css_text)
    )
    for raw_ref in candidates:
        ref = raw_ref.strip().split("?", 1)[0].split("#", 1)[0]
        if not ref or ref.startswith(("http://", "https://", "data:", "mailto:", "//")):
            continue
        if ref.startswith("/static/"):
            target = static_dir / ref.removeprefix("/static/")
        elif ref.startswith("/"):
            continue
        else:
            target = static_dir / ref
        if not target.is_file():
            broken.append(raw_ref)
    return broken


def find_stray_debug_logs(js_sources: dict[str, str]) -> dict[str, int]:
    """Return filenames with stray `console.log(...)` or `console.debug(...)` calls."""
    findings: dict[str, int] = {}
    for filename, js_text in sorted(js_sources.items()):
        count = len(_JS_DEBUG_LOG_RE.findall(js_text))
        if count:
            findings[filename] = count
    return findings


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
    css_text = _read_all_css_text()
    extra_sources = [INDEX_HTML_PATH.read_text(encoding="utf-8")] + [
        path.read_text(encoding="utf-8") for path in JS_FILES
    ]
    undefined = find_undefined_css_variables(css_text, extra_declared_sources=extra_sources)
    assert not undefined, (
        "Undefined CSS custom properties referenced across modular stylesheets: "
        f"{sorted(undefined)}"
    )


def test_static_js_id_selectors_resolve() -> None:
    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    js_sources = {path.name: path.read_text(encoding="utf-8") for path in JS_FILES}
    missing = find_missing_static_dom_ids(html_text, js_sources)
    assert not missing, (
        "Static getElementById / querySelector '#id' targets not found in index.html or JS: "
        f"{missing}"
    )


def test_static_asset_references_exist_on_disk() -> None:
    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    css_text = _read_all_css_text()
    broken = find_broken_static_asset_refs(html_text, css_text, STATIC_DIR)
    assert not broken, f"Broken static asset references in index.html/css: {broken}"


def test_modular_css_motion_and_accessibility_invariants() -> None:
    css_files = _discover_css_files()
    discovered_names = {path.name for path in CSS_DIR.glob("*.css")}
    assert discovered_names == set(EXPECTED_CSS_MODULES), (
        f"Expected modular CSS files {EXPECTED_CSS_MODULES}, found {sorted(discovered_names)}"
    )

    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    manifest_text = STYLES_CSS_PATH.read_text(encoding="utf-8")
    for name in EXPECTED_CSS_MODULES:
        href = f"/static/css/{name}"
        assert href in html_text, f"index.html missing <link> for {href}"
        assert href in manifest_text, f"styles.css manifest missing @import for {href}"

    offenders: dict[str, list[str]] = {}
    for path in css_files:
        stripped = _CSS_COMMENT_RE.sub("", path.read_text(encoding="utf-8"))
        matches = _CSS_TRANSITION_ALL_RE.findall(stripped)
        if matches:
            offenders[path.name] = matches
    assert not offenders, f"Disallowed `transition: all` declarations found: {offenders}"

    combined_css = _CSS_COMMENT_RE.sub("", _read_all_css_text())
    assert ":focus-visible" in combined_css, "Missing :focus-visible rules in modular CSS"
    assert re.search(r"@media\s*\(\s*prefers-reduced-motion\s*:\s*reduce\s*\)", combined_css), (
        "Missing @media (prefers-reduced-motion: reduce) block in modular CSS"
    )


def test_ui_js_has_no_stray_debug_logs() -> None:
    js_sources = {path.name: path.read_text(encoding="utf-8") for path in JS_FILES}
    stray = find_stray_debug_logs(js_sources)
    assert not stray, f"Stray console.log/console.debug calls found in UI JS: {stray}"


def test_frontend_static_checkers_catch_broken_tokens_ids_assets_and_logs(tmp_path: Path) -> None:
    bad_css = ":root { --accent: #3366ff; }\n.badge { color: var(--status-green); }\n"
    assert find_undefined_css_variables(bad_css) == {"--status-green"}

    bad_missing = find_missing_static_dom_ids(
        '<div id="existing-id"></div>',
        {
            "demo.js": (
                'document.getElementById("existing-id"); '
                'document.getElementById("ghost-id"); '
                'el.querySelector("#missing-btn");'
            )
        },
    )
    assert bad_missing == {"ghost-id": ["demo.js"], "missing-btn": ["demo.js"]}

    assert find_broken_static_asset_refs(
        '<script src="/static/js/missing.js"></script>',
        ".hero { background: url('/static/img/nope.png'); }",
        tmp_path,
    ) == ["/static/js/missing.js", "/static/img/nope.png"]

    assert find_stray_debug_logs({"noisy.js": 'console.log("debug");'}) == {"noisy.js": 1}


def test_pure_frontend_models_have_zero_dom_globals() -> None:
    for module_name in ("compare-model.js", "benchmark-model.js"):
        path = JS_DIR / module_name
        assert path.is_file(), f"Expected pure model module {module_name}"
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"\b(?:document|window)\.", source), (
            f"Pure model module {module_name} must not reference document/window DOM globals"
        )


def test_trigger_word_toggle_ids_exist_in_studio_markup() -> None:
    html_text = INDEX_HTML_PATH.read_text(encoding="utf-8")
    compare_js = (JS_DIR / "compare.js").read_text(encoding="utf-8")
    for html_id in (
        "generate-trigger-words",
        "composer-trigger-words",
        "benchmark-trigger-words",
    ):
        assert f'id="{html_id}"' in html_text, f"Missing #{html_id} in index.html"
    assert 'id="slot-popover-trigger-toggle"' in compare_js, (
        "Missing #slot-popover-trigger-toggle in compare.js"
    )
