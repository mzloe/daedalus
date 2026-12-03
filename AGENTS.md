## Agent skills

### Issue tracker

Issues and specs live as GitHub Issues in `mzloe/daedalus` (via `gh`). See `docs/agents/issue-tracker.md`.

### Triage labels

Default five canonical labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

## Standing Skills & Principles (Always Apply Automatically)

Read and apply the relevant skills from `~/.agents/skills/<name>/SKILL.md` whenever their trigger applies — do not wait for the user to invoke them manually:

- **Architecture & boundaries (`principle-boundary-discipline`, `ADR-0001`):** Parse, validate, narrow types, and handle errors at system boundaries (CLI args, YAML configs, HTTP **Worker**, external APIs). Inside modules, trust domain types (`@dataclass(frozen=True)`) and keep business logic in pure functions with no framework dependencies; keep stateful/UI/IO shells thin.
- **UI & user experience (`principle-experience-first`, `ADR-0004`):** Favor clarity, polish, and tight core workflows over implementation convenience. Justify every visible control, use progressive disclosure (collapsed Advanced Settings), and get spacing, contrast, alignment, feedback, and error states right.
- **Benchmarks & quantitative claims (`principle-explain-the-number`, `benchmark-checklist`, `ADR-0002`):** Before trusting or reporting any CLIP **Benchmark** score, latency, or eval result, verify what bounds it, rule out measurement artifacts (skipped/cached work, broken inputs, noise floor), and report sample count and spread alongside the number.
- **Evidence reporting (`show-me-your-work`):** Report real command outputs, verified file paths, and visual proof artifacts rather than vague summaries.

## Verification

Every ticket must satisfy `principle-prove-it-works` (`~/.agents/skills/principle-prove-it-works/SKILL.md`) before completion: passing `pytest`, `ruff`, and `mypy` is necessary but not sufficient.

- **Repo-local verification skill:** Created and self-proved in ticket `#3` at `.agents/skills/verify-daedalus/` (read and follow `~/.agents/skills/create-verification-skill/SKILL.md`). Keep it and its `features/` map current as new tabs, CLI commands, or workflows land (follow `~/.agents/skills/maintain-verification-skill/SKILL.md`).
- **UI & visual output:** Whenever a ticket adds or modifies UI or visual output, launch the real Gradio app on an ephemeral port with an isolated runs directory, drive the workflow via Playwright against system `/usr/bin/chromium` using stable `elem_id` selectors, assert zero browser console errors, visually inspect the captured screenshots for layout/contrast/clipping/UX issues (applying `principle-experience-first` and fixing what you find), verify real disk side effects, and tear down only the PID you started while keeping proof artifacts intact.
- **CLI & data pipelines:** Run the real CLI commands against sample/fixture inputs and inspect actual exit codes, stdout/stderr, and files written to disk.
