# Daedalus

Train 2D diffusion models from scratch, fine-tune SDXL 1.0 LoRA styles, and pit them against each other on the exact same seed from a local workbench.

Daedalus keeps your UI, saved Runs, and 32x32 CPU sampling on your own machine while sending heavy SDXL generation and CLIP scoring to any remote GPU Worker (such as a free Colab T4 over a Cloudflare Quick Tunnel).

![6-Slot SDXL Comparison grid](docs/assets/comparison_warrior_vs_dragon.jpg)

## Try it in 2 minutes (no GPU needed)

Seven real showcase Runs ship inside `runs/showcase/` and load offline on any CPU laptop.

1. Clone and install with [`uv`](https://docs.astral.sh/uv/):

   ```bash
   git clone https://github.com/mzloe/daedalus.git
   cd daedalus
   uv sync
   ```

2. Start the Studio UI:

   ```bash
   uv run daedalus ui
   ```

3. Open `http://127.0.0.1:7860` and click **Runs Gallery** to inspect real SDXL comparisons, Blind Mode reveals, denoising strips, Scratch DDPM progressions, and CLIP benchmark tables.

4. Optional: pull the trained 32x32 DDPM checkpoints (~125 MB) from [mzloe/daedalus-models](https://huggingface.co/mzloe/daedalus-models) to sample live on CPU in 3 to 10 seconds:

   ```bash
   hf download mzloe/daedalus-models \
     --include "ddpm_pixel_sprites/*" "ddpm_fashion_full/*" \
     --local-dir checkpoints/
   ```

   Open **Scratch DDPM** in the sidebar, pick up to 4 checkpoints, and click **Sample**.

![Daedalus Studio Runs Gallery loaded offline on CPU](docs/assets/studio_ui_gallery.jpg)

## What you can do in the Studio

### Compare up to 6 Slots on one seed

Every Comparison locks prompt, negative prompt, seed, steps, CFG scale, and resolution across all Slots, so differences come from the Style Adapters and strengths rather than random luck. You can blend two LoRAs in a single Slot, inject each adapter's trigger word per Slot automatically, and flip on **Blind Mode** to vote on shuffled `Model A / Model B` tiles before revealing what produced each image.

![Daedalus Studio Run Inspector for a 6-Slot Comparison](docs/assets/studio_ui_compare_inspector.jpg)

### Watch reverse diffusion unfold

Enable denoising strips in **Generate**, **Compare**, or **Scratch DDPM** to capture intermediate predictions from pure Gaussian noise (`t=958` or `t=999`) down to `t=0`. Putting two Slots on the same seed makes it clear where global composition locks in early and where each Style Adapter steers texture and palette later.

![SDXL and DDPM denoising progression strips](docs/assets/denoising_strip_showcase.jpg)

### Train and sample 32x32 DDPMs from scratch

Stage 1 trains a ~3.9M-parameter 2D U-Net with a cosine Noise Schedule over 1,000 timesteps, then samples deterministically with 50-step DDIM on CPU or a remote Worker. Here is the same seed (`42`) sampled across Pixel Sprites epochs 5, 15, 30, and 50 beside a Fashion-MNIST epoch 30 checkpoint:

![Stage 1 DDPM checkpoint progression from Epoch 5 to Epoch 50](docs/assets/ddpm_milestone_progression.png)

### Measure prompt adherence vs. style strength with CLIP

Daedalus scores every Slot across a fixed prompt suite using OpenCLIP (`ViT-B-32`) text-image alignment and cosine similarity to a 24-image reference style centroid (`style-tradeoff-suite-v1`, 5 neutral prompts x 4 Slots = 20 images at `1024px`, Colab T4):

| Slot | CLIP text alignment (mean +/- SD) | CLIP style similarity (mean +/- SD) | T4 time (5 imgs + CLIP) |
| :--- | :---: | :---: | :---: |
| `SDXL Base` | `0.3862 +/- 0.0341` | `0.5219 +/- 0.0683` | `155.4s` |
| `Pokemon (0.8)` | `0.3869 +/- 0.0581` | `0.5397 +/- 0.1174` | `164.4s` |
| `LoL Splash (0.8)` | `0.3334 +/- 0.0136` | `0.7828 +/- 0.0478` | `165.4s` |
| `Pokemon + LoL Blend (0.5 / 0.5)` | `0.3848 +/- 0.0336` | `0.6634 +/- 0.0777` | `174.8s` |

`LoL Splash (0.8)` pulls style similarity close to the reference ceiling (`0.78` vs `0.84`) with a small drop in neutral prompt alignment, while the 50/50 blend lifts style similarity by `+0.14` over base SDXL with flat text alignment. Read [`docs/benchmarks.md`](docs/benchmarks.md) for the trigger-word A/B experiment, per-prompt spread, and charts.

![Daedalus Studio Benchmark Inspector showing full prompt by slot image matrix](docs/assets/studio_ui_benchmark_inspector.jpg)

## How it works

```mermaid
flowchart LR
    subgraph Local["Local machine (CPU only)"]
        UI["Daedalus Studio SPA<br/>FastAPI + ES Modules"]
        Core["Domain core<br/>registry, ddpm, inference,<br/>evaluation, runs"]
        Disk["Local disk<br/>configs/*.yaml, runs/,<br/>artifacts/centroids/"]
        UI --> Core
        Core --> Disk
    end

    subgraph Remote["Remote GPU Worker (Colab T4 / CUDA)"]
        Tunnel["Cloudflare Quick Tunnel<br/>1 short HTTP POST per Slot"]
        Worker["daedalus worker<br/>Bearer-auth FastAPI"]
        Models["SDXL 1.0 + LoRA Style Adapters<br/>OpenCLIP ViT-B-32<br/>32x32 DDPM Checkpoints"]
        Tunnel --> Worker
        Worker --> Models
    end

    HF["Hugging Face Hub<br/>mzloe/daedalus-models"]

    Core -- "POST /v1/generate<br/>POST /v1/score<br/>POST /v1/ddpm/sample" --> Tunnel
    HF -. "on-demand download" .-> Models
    HF -. "optional local CPU pull" .-> Disk
```

## Documentation

- **[Training, remote Workers, and CLI](docs/training-and-cli.md):** Colab T4 notebooks, registered Style Adapters, Hugging Face weights ([mzloe/daedalus-models](https://huggingface.co/mzloe/daedalus-models)), and CLI commands.
- **[CLIP benchmarks and trigger-word A/B](docs/benchmarks.md):** Full spread tables, trigger-word injection A/B results, methodology, and plots.
- **[Glossary](GLOSSARY.md):** Canonical domain terms used across the codebase and UI.
- **[Architecture Decision Records](docs/adr/):** Why Daedalus uses [vertical domain modules](docs/adr/0001-functional-core-inside-domain-modules.md), [CLIP centroids over FID](docs/adr/0002-clip-centroid-metrics-over-fid.md), [per-Slot HTTP Worker pools](docs/adr/0003-per-slot-http-worker-pool-over-quick-tunnels.md), and a [no-build dark Studio SPA with Blind Mode](docs/adr/0004-studio-ui-layout-and-blind-mode.md).

## Contributing and license

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for local setup, test commands, and contribution ideas.

Released under the [MIT License](LICENSE).
