# Training, remote Workers, and CLI reference

All trained weights live publicly on Hugging Face Hub at [mzloe/daedalus-models](https://huggingface.co/mzloe/daedalus-models) and match [`configs/registry.yaml`](../configs/registry.yaml).

## Colab T4 notebooks

Every heavy GPU workflow runs from a thin notebook in [`notebooks/`](../notebooks/) that shells out to the `daedalus` CLI:

1. **[`notebooks/stage1_ddpm_training.ipynb`](../notebooks/stage1_ddpm_training.ipynb):** Train Stage 1 32x32 from-scratch DDPM Scratch Checkpoints (`pixel_sprites` or `fashion_mnist_full`) and export milestone `.pt` files to Google Drive.
2. **[`notebooks/stage2_prepare_lol_dataset.ipynb`](../notebooks/stage2_prepare_lol_dataset.ipynb):** Download Riot Data Dragon champion splash arts (skipping chroma entries and 403/404 splashes), write a Diffusers `metadata.jsonl`, and compute the 24-image CLIP reference centroid.
3. **[`notebooks/stage2_lora_training.ipynb`](../notebooks/stage2_lora_training.ipynb):** Fine-tune a rank-16 SDXL 1.0 UNet LoRA Style Adapter (`pokemon`, `lol`, or `anime`) in FP16 with 8-bit Adam and gradient checkpointing on a free 16 GB Colab T4.
4. **[`notebooks/colab_worker_tunnel.ipynb`](../notebooks/colab_worker_tunnel.ipynb):** Launch `daedalus worker` with SDXL preloaded behind a free Cloudflare Quick Tunnel and print a `(url, token)` pair to paste into the local Studio's **Worker Pool**. You can add multiple Workers from different Colab accounts for automatic failover.

## Registered Style Adapters

| ID | Trigger word | Default strength | Dataset |
| :--- | :--- | :---: | :--- |
| `pokemon-sdxl-lora` | `pokemon style illustration` | `0.8` | `diffusers/pokemon-gpt4-captions` |
| `lol-splash-sdxl-lora` | `league champion splash art` | `0.8` | Riot Data Dragon champion splashes |
| `anime-sdxl-lora` | `anime cel shading style` | `0.75` | `lambdalabs/naruto-blip-captions` |

## CLI commands

```bash
# Validate configs/registry.yaml and all YAML training/benchmark configs
uv run daedalus validate

# Launch the local Studio UI (use --mode mock to test without a GPU)
uv run daedalus ui
uv run daedalus ui --mode mock

# Sample one or more 32x32 Scratch Checkpoints locally on CPU
uv run daedalus ddpm sample \
  --checkpoint checkpoints/ddpm_pixel_sprites/epoch_050.pt \
  --seed 42 \
  --steps 50

# Train Stage 1 DDPM locally (smoke test config runs in seconds on CPU)
uv run daedalus ddpm train --config configs/ddpm_fashion_mnist.yaml --device cpu

# Run a CLIP Benchmark from the CLI (mock or against a live Worker)
uv run daedalus benchmark --config configs/benchmark_styles.yaml --mock

# Start an authenticated GPU Worker (typically inside Colab)
uv run daedalus worker --registry configs/registry.yaml --preload-sdxl
```

### `daedalus benchmark` exit codes

- **`0`**: Complete **Benchmark** **Run** saved to disk.
- **`3`**: Partial save after a mid-suite **Worker** failure — a `[Partial]` **Benchmark** **Run** is saved to disk, with its `manifest.json` / `benchmark/scores.csv` paths and error detail printed to `stderr`.
- **`1`**: Validation error or total failure with no saved **Run**.
