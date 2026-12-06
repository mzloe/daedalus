# Daedalus

Daedalus is a local 2D diffusion workbench. You can train 32x32 DDPM **Scratch Checkpoints** from random noise, fine-tune SDXL 1.0 LoRA **Style Adapters**, compare 2 to 6 **Slots** side by side with the same seed (including Blind Mode voting), and score prompt adherence against style similarity with CLIP.

Your UI and saved **Runs** live on your own machine. Heavy GPU work runs on any remote **Worker** (for example a free Colab T4 over a Cloudflare Quick Tunnel), while the UI, offline gallery, and 32x32 DDPM sampling run locally on CPU.

![Daedalus Studio Runs Gallery loaded offline on CPU](docs/assets/studio_ui_gallery.jpg)

## Try it on a CPU-only machine in 2 minutes

No GPU is required to explore real results or sample the 32x32 from-scratch models.

1. Install dependencies with [`uv`](https://docs.astral.sh/uv/):

   ```bash
   git clone https://github.com/mzloe/daedalus.git
   cd daedalus
   uv sync
   ```

2. Launch the local Studio UI:

   ```bash
   uv run daedalus ui
   ```

3. Open `http://127.0.0.1:7860` and click **Runs Gallery**. Seven real **Runs** live under `runs/showcase/` and load immediately: five SDXL **Runs** generated on a Colab T4 **Worker** (two 6-Slot **Comparisons** including Blind Mode reveal, two single-Slot Generate outputs stored as 1-Slot `comparison` **Runs**, and a 20-image CLIP **Benchmark**) plus two Stage 1 **Scratch Checkpoint** **Runs** sampled locally on CPU.

4. Optional: download the trained 32x32 DDPM **Scratch Checkpoints** (~125 MB total) from [mzloe/daedalus-models](https://huggingface.co/mzloe/daedalus-models) to sample live on your CPU in ~3 to 10 seconds:

   ```bash
   hf download mzloe/daedalus-models \
     --include "ddpm_pixel_sprites/*" "ddpm_fashion_full/*" \
     --local-dir checkpoints/
   ```

   Open **Scratch DDPM** in the left sidebar, pick 1 to 4 checkpoints, and click **Sample**.

## What you can do inside the Studio

### Compare up to 6 Slots on the exact same seed

Every **Comparison** locks prompt, negative prompt, seed, steps, CFG scale, and resolution across all **Slots**, so visual differences come from the **Style Adapters** and weights rather than lucky noise draws. You can also blend two **Style Adapters** in a single **Slot** and turn on **Blind Mode** to vote on shuffled `Model A / Model B` tiles before revealing what generated each one.

![6-Slot SDXL Comparison grid](docs/assets/comparison_warrior_vs_dragon.jpg)

Click any saved **Run** in **Runs Gallery** to inspect every **Slot**, zoom in a lightbox, compare denoising strips, or click **Reload into Compare** to fork its exact settings.

![Daedalus Studio Run Inspector for a 6-Slot Comparison](docs/assets/studio_ui_compare_inspector.jpg)

### Watch reverse diffusion happen step by step

Turn on denoising strips in **Generate**, **Compare**, or **Scratch DDPM** to capture intermediate predictions from pure Gaussian noise (`t=958` or `t=999`) down to `t=0`. Comparing two **Slots** on the same seed makes it obvious where structure locks in early and where each **Style Adapter** steers texture and color later.

![SDXL and DDPM denoising progression strips](docs/assets/denoising_strip_showcase.jpg)

### Train and sample 32x32 DDPM models from scratch

Stage 1 uses a ~3.9M-parameter 2D U-Net (`base_channels=64`), a cosine **Noise Schedule**, and 1000 training timesteps. At sampling time, deterministic 50-step DDIM runs locally on CPU or on a connected **Worker**. Below is the same seed (`42`) sampled across Pixel Sprites epochs 5, 15, 30, and 50, next to a converged Fashion-MNIST epoch 30 **Scratch Checkpoint**:

![Stage 1 DDPM checkpoint progression from Epoch 5 to Epoch 50](docs/assets/ddpm_milestone_progression.png)

All registered Pixel Sprites and Fashion-MNIST **Scratch Checkpoints** in [`configs/registry.yaml`](configs/registry.yaml) use `kind: huggingface`, so they work on a **Worker** automatically and on local CPU whenever downloaded into `checkpoints/`.

## Per-Slot trigger-word injection

Each Stage 2 **Style Adapter** was trained with a caption prefix (`trigger_word` in [`configs/registry.yaml`](configs/registry.yaml)):

| Style Adapter | Trigger word | Default strength | Training set |
| :--- | :--- | :---: | :--- |
| `pokemon-sdxl-lora` | `pokemon style illustration` | `0.8` | `diffusers/pokemon-gpt4-captions` |
| `lol-splash-sdxl-lora` | `league champion splash art` | `0.8` | Riot Data Dragon champion splashes |
| `anime-sdxl-lora` | `anime cel shading style` | `0.75` | `lambdalabs/naruto-blip-captions` |

In early **Comparisons** and our first **Benchmark** run (`2026-12-05`), sending only the neutral prompt meant the LoRA weights barely fired, so `SDXL Base`, `Pokemon`, `LoL Splash`, and the blend looked nearly identical.

PR #18 added `apply_slot_trigger_words()` in [`src/daedalus/inference/planner.py`](src/daedalus/inference/planner.py):

- For any **Slot** with active **Style Adapters** (`strength > 0`), Daedalus prepends each adapter's `trigger_word` ordered by descending strength and deduplicated case-insensitively.
- Bare **Base Model** **Slots** and zero-strength adapters leave the prompt untouched.
- Stored **Run** manifests and **Blind Mode** titles keep your clean user prompt.
- During a CLIP **Benchmark**, generation uses the trigger-injected prompt, while CLIP text alignment still scores the image against the raw neutral prompt so trigger text cannot inflate text scores.

The controlled A/B below ran the exact same `style-tradeoff-suite-v1` suite (seed `2026`, 25 steps, CFG `7.5`, 1024px) before and after PR #18 across two Colab T4 sessions 11 hours apart. Compare the committed pre-trigger table in [`docs/benchmarks/pre_trigger_20261205_scores.csv`](docs/benchmarks/pre_trigger_20261205_scores.csv) against [`runs/showcase/20261206_064750_benchmark_showcase-style-tradeoff-v1/benchmark/scores.csv`](runs/showcase/20261206_064750_benchmark_showcase-style-tradeoff-v1/benchmark/scores.csv): `SDXL Base` reproduced identical CLIP text and style scores to 6 decimal places on all 5/5 prompts, while every adapter **Slot** shifted cleanly into its trained style:

![Controlled A/B comparison before and after per-Slot trigger-word injection](docs/assets/trigger_word_ab_visual.jpg)

## Quantitative CLIP Benchmark results

We evaluate style transfer with OpenCLIP (`ViT-B-32`, `laion2b_s34b_b79k`) across [`configs/benchmark_styles.yaml`](configs/benchmark_styles.yaml) (`style-tradeoff-suite-v1`: 5 neutral prompts x 4 **Slots** = 20 images at `1024x1024`, seed `2026`, 25 steps, CFG `7.5`, Colab T4). See [ADR-0002](docs/adr/0002-clip-centroid-metrics-over-fid.md) for why we use CLIP alignment plus 24-image reference centroids instead of FID.

![CLIP Benchmark trade-off scatter and per-prompt style similarity bars](docs/assets/clip_benchmark_tradeoff.png)

### Numbers with spread (`n = 5` prompts per Slot)

| Slot | Target centroid | CLIP text alignment mean +/- sample SD `[min, max]` | CLIP style similarity mean +/- sample SD `[min, max]` | Style delta vs. pre-trigger | Total T4 time (5 images + CLIP) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `SDXL Base` | 50/50 suite average | `0.3862 +/- 0.0341` `[0.3391, 0.4301]` | `0.5219 +/- 0.0683` `[0.4193, 0.5840]` | `+0.0000` (5/5 identical scores) | `155.4s` (~31.1s/img) |
| `Pokemon (0.8)` | Pokemon (24-img ref, self-sim `0.8115`) | `0.3869 +/- 0.0581` `[0.3229, 0.4674]` | `0.5397 +/- 0.1174` `[0.4026, 0.7004]` | `+0.1014` (`0.4383 -> 0.5397`) | `164.4s` (~32.9s/img) |
| `LoL Splash (0.8)` | LoL Splash (24-img ref, self-sim `0.8370`) | `0.3334 +/- 0.0136` `[0.3168, 0.3546]` | `0.7828 +/- 0.0478` `[0.7348, 0.8627]` | `+0.2160` (`0.5668 -> 0.7828`) | `165.4s` (~33.1s/img) |
| `Pokemon + LoL Blend (0.5 / 0.5)` | 50/50 normalized blend | `0.3848 +/- 0.0336` `[0.3534, 0.4327]` | `0.6634 +/- 0.0777` `[0.5420, 0.7263]` | `+0.1163` (`0.5471 -> 0.6634`) | `174.8s` (~35.0s/img) |

Spread above and in the scatter plot uses sample standard deviation (`ddof = 1`, `n = 5`). The Studio UI and `manifest.json` `slot_summaries` report population standard deviation (`ddof = 0`, smaller by `sqrt(4/5)`). Per-Slot runtimes come from `slots[*].elapsed_seconds` in [`runs/showcase/20261206_064750_benchmark_showcase-style-tradeoff-v1/manifest.json`](runs/showcase/20261206_064750_benchmark_showcase-style-tradeoff-v1/manifest.json).

### Verification checks and what bounds these numbers

- **Did every cell actually run?** Yes. The raw Colab T4 benchmark runs generated `20/20` unique `1024x1024` PNG images per run (`0` errors, `0` skipped cells, `0` missing centroids). To keep the repository lightweight, the committed gallery copies under `runs/showcase/` are downscaled JPEGs (`512x512` for **Benchmark** matrix tiles, `768x768` for **Comparison** tiles), while the committed `scores.csv` files preserve the exact scores measured on the raw `1024x1024` outputs. Comparing [`docs/benchmarks/pre_trigger_20261205_scores.csv`](docs/benchmarks/pre_trigger_20261205_scores.csv) with the post-trigger `scores.csv` confirms `SDXL Base` stayed identical to 6 decimal places across all 5 prompts (`0.339081`, `0.369487`, `0.393520`, `0.398987`, `0.430115`), ruling out baseline drift.
- **What limits runtime?** Colab T4 FP16 SDXL UNet denoising at `1024x1024` takes ~31 to 35 seconds per cell (including LoRA weight application and CLIP scoring). Adding two adapters in the blend adds ~3.9 seconds per image over bare `SDXL Base`.
- **What the trade-off actually shows (and where sample size limits claims):**
  - `LoL Splash (0.8)` jumps to `0.7828 +/- 0.0478` style similarity (94% of the `0.8370` internal similarity of the Riot reference set) and beats `SDXL Base` on 5/5 prompts, while pulling neutral CLIP text alignment down by `-0.0528` (`0.3862 -> 0.3334`, lower on 4/5 prompts).
  - `Pokemon (0.8)` has high spread (`SD = 0.1174`) because its training set contains isolated creatures. On creature prompts it rises sharply (`flame-fox`: `0.7004`, `alchemist-owl`: `0.5770`), while on architecture and two-person scenes it stays low (`sky-citadel`: `0.4489`, `harbor-duel`: `0.4026`). Its text alignment (`0.3869 +/- 0.0581`) is within noise of `SDXL Base` (`0.3862 +/- 0.0341`), so there is no measurable text-alignment difference between them at `n = 5`.
  - `Pokemon + LoL Blend (0.5 / 0.5)` is measured against the exact same 50/50 centroid as `SDXL Base`. It lifts style similarity by `+0.1415` over Base (`0.5219 -> 0.6634`, winning 5/5 prompts) while keeping text alignment flat (`0.3848` vs `0.3862`).

![Daedalus Studio Benchmark Inspector showing full prompt by slot image matrix](docs/assets/studio_ui_benchmark_inspector.jpg)

## Architecture

Daedalus splits into vertical domain modules under `src/daedalus/` with immutable frozen dataclasses and pure planning/metric functions inside each module, surrounded by thin FastAPI, PyTorch, and disk adapters. See [`GLOSSARY.md`](GLOSSARY.md) for domain terms and [`docs/adr/`](docs/adr/) for the four architecture decisions.

```mermaid
flowchart LR
    subgraph Local["Local machine (CPU only)"]
        UI["Daedalus Studio SPA<br/>FastAPI + ES Modules<br/>(ADR-0004)"]
        Core["Domain core<br/>registry, ddpm, inference,<br/>evaluation, runs (ADR-0001)"]
        Disk["Local disk<br/>configs/*.yaml, runs/,<br/>runs/showcase/, artifacts/centroids/"]
        UI --> Core
        Core --> Disk
    end

    subgraph Remote["Remote GPU Worker (Colab T4 / CUDA)"]
        Tunnel["Cloudflare Quick Tunnel<br/>1 short HTTP POST per Slot (ADR-0003)"]
        Worker["daedalus worker<br/>Bearer-auth FastAPI"]
        Models["SDXL 1.0 + LoRA Style Adapters<br/>OpenCLIP ViT-B-32 (ADR-0002)<br/>32x32 DDPM Checkpoints"]
        Tunnel --> Worker
        Worker --> Models
    end

    HF["Hugging Face Hub<br/>mzloe/daedalus-models"]

    Core -- "POST /v1/generate<br/>POST /v1/score<br/>POST /v1/ddpm/sample" --> Tunnel
    HF -. "on-demand download" .-> Models
    HF -. "optional local CPU pull" .-> Disk
```

### Architecture decision records and domain docs

- [`GLOSSARY.md`](GLOSSARY.md): canonical names for **Base Model**, **Style Adapter**, **Scratch Checkpoint**, **Noise Schedule**, **Slot**, **Comparison**, **Benchmark**, **Run**, and **Worker**.
- [`docs/adr/0001-functional-core-inside-domain-modules.md`](docs/adr/0001-functional-core-inside-domain-modules.md): vertical domain modules with frozen dataclasses and thin hardware/IO shells.
- [`docs/adr/0002-clip-centroid-metrics-over-fid.md`](docs/adr/0002-clip-centroid-metrics-over-fid.md): CLIP text-image alignment + 24-image reference centroids instead of FID.
- [`docs/adr/0003-per-slot-http-worker-pool-over-quick-tunnels.md`](docs/adr/0003-per-slot-http-worker-pool-over-quick-tunnels.md): one short authenticated HTTP POST per **Slot** plus multi-**Worker** failover to avoid Cloudflare Quick Tunnel 125s timeouts.
- [`docs/adr/0004-studio-ui-layout-and-blind-mode.md`](docs/adr/0004-studio-ui-layout-and-blind-mode.md): full-bleed dark Studio SPA (zero Node build step) and **Blind Mode** contract.

## Models and Colab notebooks

- **Trained weights on Hugging Face:** [https://huggingface.co/mzloe/daedalus-models](https://huggingface.co/mzloe/daedalus-models) (SDXL LoRA **Style Adapters**, Pixel Sprites and Fashion-MNIST **Scratch Checkpoints**, and training plans matching [`configs/registry.yaml`](configs/registry.yaml)).
- **Colab T4 notebooks:**
  1. [`notebooks/stage1_ddpm_training.ipynb`](notebooks/stage1_ddpm_training.ipynb): train Stage 1 32x32 DDPM **Scratch Checkpoints** (Pixel Sprites or Fashion-MNIST) and save milestone `.pt` files.
  2. [`notebooks/stage2_prepare_lol_dataset.ipynb`](notebooks/stage2_prepare_lol_dataset.ipynb): fetch Riot Data Dragon champion splash arts (skipping chromas and 403/404 entries) and precompute the 24-image CLIP centroid.
  3. [`notebooks/stage2_lora_training.ipynb`](notebooks/stage2_lora_training.ipynb): train Stage 2 SDXL 1.0 UNet LoRA **Style Adapters** (Pokemon, League Splash, or Anime) on free Colab T4 FP16.
  4. [`notebooks/colab_worker_tunnel.ipynb`](notebooks/colab_worker_tunnel.ipynb): start `daedalus worker` with SDXL preloaded behind a Cloudflare Quick Tunnel and print the `(url, token)` pair to paste into the Studio's **Worker Pool**.

## Useful CLI commands

```bash
# Validate configs/registry.yaml and all YAML training/benchmark configs
uv run daedalus validate

# Start local Studio UI (use --mode mock to test Compare and Benchmark flows with zero GPU)
uv run daedalus ui
uv run daedalus ui --mode mock

# Sample a 32x32 Scratch Checkpoint locally on CPU
uv run daedalus ddpm sample --checkpoint checkpoints/ddpm_pixel_sprites/epoch_050.pt --seed 42 --steps 50

# Run a CLIP Benchmark from the CLI (mock or against a live Worker URL)
uv run daedalus benchmark --config configs/benchmark_styles.yaml --mock
```

## Jump in and contribute

This repo is built to be fun to read and easy to hack on, even without a local GPU. Everything in `src/daedalus/ui/static/` is plain HTML, CSS, and ES modules with no build step, and `--mode mock` lets you test every workflow locally in seconds.

Good places to start:

1. **Add a new Style Adapter.** Train a rank-16 SDXL LoRA with [`notebooks/stage2_lora_training.ipynb`](notebooks/stage2_lora_training.ipynb), drop its centroid JSON into `artifacts/centroids/`, and add one entry with a `trigger_word` in [`configs/registry.yaml`](configs/registry.yaml).
2. **Add a prompt suite.** Copy [`configs/benchmark_styles.yaml`](configs/benchmark_styles.yaml) to test new subjects (for example portraits, interiors, or line art) and compare CLIP trade-offs at larger `n`.
3. **Experiment with Stage 1 DDPM.** Try a linear vs. cosine **Noise Schedule** (`configs/ddpm_fashion_mnist.yaml`), add EMA weights or classifier-free guidance to [`src/daedalus/ddpm/`](src/daedalus/ddpm/), and compare checkpoints side by side in **Scratch DDPM**.
4. **Run the full local check suite before opening a PR:**

   ```bash
   uv run pytest
   uv run ruff check .
   uv run mypy src tests
   uv run daedalus validate
   ```

   If you touch UI or Run persistence code, also run the Playwright suite documented in [`.agents/skills/verify-daedalus/SKILL.md`](.agents/skills/verify-daedalus/SKILL.md).
