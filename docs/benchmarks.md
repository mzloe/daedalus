# CLIP benchmarks and trigger-word A/B analysis

Daedalus evaluates style transfer quantitatively with OpenCLIP (`ViT-B-32`, `laion2b_s34b_b79k`) across [`configs/benchmark_styles.yaml`](../configs/benchmark_styles.yaml) (`style-tradeoff-suite-v1`: 5 neutral prompts x 4 Slots = 20 images at `1024x1024`, seed `2026`, 25 steps, CFG `7.5`, Colab T4). See [ADR-0002](adr/0002-clip-centroid-metrics-over-fid.md) for why Daedalus pairs CLIP text-image alignment with 24-image reference centroids instead of FID.

## Why per-Slot trigger words matter

Each Stage 2 Style Adapter is trained with a caption prefix (`trigger_word` in [`configs/registry.yaml`](../configs/registry.yaml)):

| Style Adapter | Trigger word | Default strength | Training set |
| :--- | :--- | :---: | :--- |
| `pokemon-sdxl-lora` | `pokemon style illustration` | `0.8` | `diffusers/pokemon-gpt4-captions` |
| `lol-splash-sdxl-lora` | `league champion splash art` | `0.8` | Riot Data Dragon champion splashes |
| `anime-sdxl-lora` | `anime cel shading style` | `0.75` | `lambdalabs/naruto-blip-captions` |

Sending only a neutral prompt leaves SDXL LoRA weights mostly dormant, so Base SDXL, single adapters, and blends look nearly identical. Daedalus solves this automatically per Slot (`apply_slot_trigger_words()` in [`src/daedalus/inference/planner.py`](../src/daedalus/inference/planner.py)):

- For any Slot with active Style Adapters (`strength > 0`), Daedalus prepends each adapter's `trigger_word`, ordered by descending strength and deduplicated case-insensitively.
- Bare Base Model Slots and zero-strength adapters leave the prompt untouched.
- Stored Run manifests and Blind Mode titles keep the original neutral user prompt so labels never leak.
- During a CLIP Benchmark, generation uses the trigger-injected prompt, while CLIP text alignment still scores the image against the raw neutral prompt so trigger words cannot inflate text scores.

### Controlled A/B comparison

Running the exact same `style-tradeoff-suite-v1` suite (seed `2026`, 25 steps, CFG `7.5`, `1024px`) before and after enabling automatic per-Slot trigger injection across two Colab T4 sessions confirms the effect. Comparing [`docs/benchmarks/pre_trigger_20261205_scores.csv`](benchmarks/pre_trigger_20261205_scores.csv) against [`runs/showcase/20261206_064750_benchmark_showcase-style-tradeoff-v1/benchmark/scores.csv`](../runs/showcase/20261206_064750_benchmark_showcase-style-tradeoff-v1/benchmark/scores.csv), `SDXL Base` reproduced identical CLIP text and style scores to 6 decimal places on all 5/5 prompts while every adapter Slot shifted cleanly into its trained style:

![Controlled A/B comparison before and after per-Slot trigger-word injection](assets/trigger_word_ab_visual.jpg)

## Full Benchmark results (`n = 5` prompts per Slot)

The figure below was generated offline from the two benchmark CSVs (hollow markers = before trigger injection, filled markers = after, error bars = +/- 1 sample SD). Inside the Studio UI, the Benchmark tab defaults to an interactive grouped bar chart with a scatter toggle.

![CLIP Benchmark trade-off scatter and per-prompt style similarity bars](assets/clip_benchmark_tradeoff.png)

| Slot | Target centroid | CLIP text alignment mean +/- sample SD `[min, max]` | CLIP style similarity mean +/- sample SD `[min, max]` | Style delta vs. pre-trigger | Total T4 time (5 images + CLIP) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `SDXL Base` | 50/50 suite average | `0.3862 +/- 0.0341` `[0.3391, 0.4301]` | `0.5219 +/- 0.0683` `[0.4193, 0.5840]` | `+0.0000` (5/5 identical) | `155.4s` (~31.1s/img) |
| `Pokemon (0.8)` | Pokemon (24-img ref, self-sim `0.8115`) | `0.3869 +/- 0.0581` `[0.3229, 0.4674]` | `0.5397 +/- 0.1174` `[0.4026, 0.7004]` | `+0.1014` (`0.4383 -> 0.5397`) | `164.4s` (~32.9s/img) |
| `LoL Splash (0.8)` | LoL Splash (24-img ref, self-sim `0.8370`) | `0.3334 +/- 0.0136` `[0.3168, 0.3546]` | `0.7828 +/- 0.0478` `[0.7348, 0.8627]` | `+0.2160` (`0.5668 -> 0.7828`) | `165.4s` (~33.1s/img) |
| `Pokemon + LoL Blend (0.5 / 0.5)` | 50/50 normalized blend | `0.3848 +/- 0.0336` `[0.3534, 0.4327]` | `0.6634 +/- 0.0777` `[0.5420, 0.7263]` | `+0.1163` (`0.5471 -> 0.6634`) | `174.8s` (~35.0s/img) |

Spread above and in the chart uses sample standard deviation (`ddof = 1`, `n = 5`). The Studio UI and `manifest.json` `slot_summaries` report population standard deviation (`ddof = 0`, smaller by `sqrt(4/5)`). Per-Slot timings come from `slots[*].elapsed_seconds` in [`runs/showcase/20261206_064750_benchmark_showcase-style-tradeoff-v1/manifest.json`](../runs/showcase/20261206_064750_benchmark_showcase-style-tradeoff-v1/manifest.json).

## Measurement checks and limits

- **Completeness:** Each Colab T4 run generated `20/20` unique `1024x1024` PNGs (`0` errors, `0` skipped cells, `0` missing centroids). Committed gallery thumbnails under `runs/showcase/` are downscaled JPEGs (`512x512` for Benchmark tiles, `768x768` for Comparison tiles) to keep the repository lightweight, while `scores.csv` preserves the exact scores from the raw `1024x1024` outputs.
- **Baseline stability:** `SDXL Base` matched to 6 decimal places across all 5 prompts (`0.339081`, `0.369487`, `0.393520`, `0.398987`, `0.430115`) between runs, ruling out baseline drift.
- **Runtime bound:** FP16 SDXL UNet denoising at `1024x1024` on a Colab T4 takes ~31 to 35 seconds per cell (including LoRA loading and CLIP scoring). Blending two adapters adds ~3.9 seconds per image over bare `SDXL Base`.
- **Subject-match sensitivity at `n = 5`:**
  - `LoL Splash (0.8)` reaches `0.7828 +/- 0.0478` style similarity (94% of the `0.8370` internal similarity of the Riot reference set) and beats `SDXL Base` on 5/5 prompts, at a `-0.0528` drop in neutral CLIP text alignment (`0.3862 -> 0.3334`, lower on 4/5 prompts).
  - `Pokemon (0.8)` has wide spread (`SD = 0.1174`) because its training data consists of isolated creatures. Creature prompts score high (`flame-fox`: `0.7004`, `alchemist-owl`: `0.5770`), while architecture and two-person scenes stay low (`sky-citadel`: `0.4489`, `harbor-duel`: `0.4026`). Its text alignment (`0.3869 +/- 0.0581`) is within noise of `SDXL Base` at `n = 5`.
  - `Pokemon + LoL Blend (0.5 / 0.5)` is scored against the exact same 50/50 centroid as `SDXL Base`, lifting style similarity by `+0.1415` (`0.5219 -> 0.6634`, winning 5/5 prompts) while keeping text alignment flat (`0.3848` vs `0.3862`).
