## Agent skills

### Issue tracker

Issues and specs live as GitHub Issues in `mzloe/daedalus` (via `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five canonical labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

## Verification

Every ticket must satisfy `principle-prove-it-works` before completion: passing `pytest`, `ruff`, and `mypy` is necessary but not sufficient.

- **Repo-local verification skill:** Created and self-proved in ticket `#3` at `.agents/skills/verify-daedalus/` (using `create-verification-skill`). Keep it and its `features/` map current as new tabs, CLI commands, or workflows land (using `maintain-verification-skill`).
- **UI & visual output:** Whenever a ticket adds or modifies UI or visual output, launch the real Gradio app on an ephemeral port with an isolated runs directory, drive the workflow via Playwright against system `/usr/bin/chromium` using stable `elem_id` selectors, assert zero browser console errors, visually inspect the captured screenshots for layout/contrast/clipping/UX issues (and fix what you find), verify real disk side effects, and tear down only the PID you started while keeping proof artifacts intact.
- **CLI & data pipelines:** Run the real CLI commands against sample/fixture inputs and inspect actual exit codes, stdout/stderr, and files written to disk.
- **Benchmarks:** Apply `benchmark-checklist` when implementing or evaluating quantitative CLIP **Benchmark** outputs.
