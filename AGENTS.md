# Daedalus Agent Guide

## Repo Context

- **Domain vocabulary & architecture:** Read [GLOSSARY.md](GLOSSARY.md) and relevant [docs/adr/](docs/adr/) entries before naming, designing, or modifying code ([docs/agents/domain.md](docs/agents/domain.md)).
- **Issue tracker:** Use `gh` against `mzloe/daedalus` per [docs/agents/issue-tracker.md](docs/agents/issue-tracker.md) and canonical labels in [docs/agents/triage-labels.md](docs/agents/triage-labels.md).
- **Studio UI design references:** Consult [docs/design/studio-ui-reference.md](docs/design/studio-ui-reference.md) and [docs/adr/0004-studio-ui-layout-and-blind-mode.md](docs/adr/0004-studio-ui-layout-and-blind-mode.md) when designing or editing Studio UI/UX.
- **Code review standards:** Consult [CODING_STANDARDS.md](CODING_STANDARDS.md) during code review for judgement calls beyond automated checks.

## Verification & Checks

- **Baseline checks:** Run `./scripts/check.sh` before committing.
- **Live Studio UI, Runs, and CLI verification:** Follow [.agents/skills/verify-daedalus/SKILL.md](.agents/skills/verify-daedalus/SKILL.md) after changing `src/daedalus/ui/`, `src/daedalus/runs/`, `src/daedalus/cli/`, or visual workflows, and inspect every captured screenshot directly.

## Standing Skills

These installed skills have `disable-model-invocation: true`; read the file whenever its branch applies:

- **Boundaries & adapters** (wiring CLI args, YAML config, HTTP **Worker** calls, or FastAPI routers): `~/.agents/skills/principle-boundary-discipline/SKILL.md`
- **Experience first** (product, UX, API ergonomics, or feature-scope tradeoffs): `~/.agents/skills/principle-experience-first/SKILL.md`
- **Explain the number** (before trusting or reporting any CLIP **Benchmark** score, latency, or quantitative claim): `~/.agents/skills/principle-explain-the-number/SKILL.md`
- **Benchmark checklist** (vetting a performance speedup, regression, or timing comparison): `~/.agents/skills/benchmark-checklist/SKILL.md`
- **Prove it works** (before declaring any task done — verify live behavior, real disk outputs, and diff): `~/.agents/skills/principle-prove-it-works/SKILL.md`
- **Decision trail** (long-running, autonomous, or multi-phase runs that need a `decisions.tsv` log): `~/.agents/skills/show-me-your-work/SKILL.md`
- **Verification upkeep** (auditing or updating `.agents/skills/verify-daedalus/` and its feature map after surface changes): `~/.agents/skills/maintain-verification-skill/SKILL.md`
