# Daedalus verification map

This directory is the maintained source for verifying the user-facing behavior of Daedalus. Read this index before driving the app, then follow the matching feature recipe.

## Baseline preconditions

- Launch Daedalus Studio on an ephemeral `127.0.0.1` port with a disposable `--state-dir` outside the repository (for example `/tmp/daedalus-verify-<run_id>`).
- Pass `--seed` to populate isolated local `runs/` and `runs/showcase/` directories with representative Comparison, Benchmark, and Scratch DDPM Runs.
- Run `verify_daedalus.py doctor --state-dir "$VERIFY_DIR"` and require `healthy: true`, `app_title: "Daedalus Studio"`, and `/usr/bin/chromium` present.
- Never drive an instance that was not started by the current verification run.

## Driving conventions

- Prefer stable `elem_id` selectors and ARIA roles (`role="tab"`, button/radio text) over coordinates or fragile DOM indices.
- Assert zero browser `console.error` messages and zero uncaught `pageerror` exceptions on every browser journey.
- Verify on-disk side effects (`manifest.json`, PNG assets, `benchmark/scores.csv`) alongside UI state.
- Visually inspect every captured PNG screenshot for layout, contrast, clipping, and hierarchy issues.
- Stop only the PID started by this run during cleanup. Never remove proof artifacts in `$VERIFY_DIR/proof/`.

## Proof and skip reporting

- Capture both the user action and the resulting state, not only a final static screen.
- UI proof includes full-page PNG screenshots and `$VERIFY_DIR/proof/report.json`.
- CLI proof includes the exact command, stdout, stderr, and exit code.
- Report any unreachable or not-yet-implemented path honestly in `Gotchas` with its blocking ticket; never weaken a journey to fake a pass.

## Features

- [Studio Shell & Worker Pool Header](./studio-shell.md) covers dark-slate 30/70 layout, compact top Worker Pool status pill, tab navigation, and collapsed Advanced Settings.
- [Runs Gallery](./runs-gallery.md) covers offline listing across local and showcase Runs, origin/kind/search filtering, image/strip/Benchmark preview, parameter reload into Compare controls, and live disk refresh.
- [CLI Config Validation](./cli-validate.md) covers `daedalus validate` on valid and invalid YAML registries and configs.
- [Compare](./compare.md) covers the Compare control rail, Blind Mode toggle, and reloaded parameters (live Slot execution wires in Ticket #6).
