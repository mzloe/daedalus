# Daedalus

Daedalus is a diffusion model training and comparison workbench for training models from scratch, fine-tuning style adapters on pretrained models, and comparing their outputs side-by-side.

## Language

### Models & Artifacts

**Base Model**:
A pretrained diffusion foundation model that generates images from prompts on its own or serves as the canvas for one or more **Style Adapters**.
_Avoid_: model, foundation, checkpoint

**Style Adapter**:
A lightweight fine-tuned weight artifact trained on a target visual style and applied onto a **Base Model** at a chosen strength.
_Avoid_: model, finetune, patch, weights

**Scratch Checkpoint**:
A saved state of a from-scratch diffusion model captured at a specific training epoch.
_Avoid_: model, weights, snapshot

**Noise Schedule**:
The variance schedule governing how noise is progressively added during forward diffusion and removed during reverse sampling.
_Avoid_: beta schedule, sampler config

### Comparisons & Evaluation

**Slot**:
One candidate configuration inside a **Comparison**: either a **Base Model** paired with zero or more weighted **Style Adapters**, or a **Scratch Checkpoint**.
_Avoid_: column, card, branch, candidate

**Comparison**:
A controlled side-by-side generation across two or more **Slots** sharing the same prompt, seed, step count, guidance scale, and resolution.
_Avoid_: grid, battle, eval

**Benchmark**:
A quantitative evaluation of selected **Slots** across a fixed prompt suite, measuring text-to-image alignment and target-style similarity.
_Avoid_: eval, metrics, test

**Run**:
One persisted execution of a **Comparison** or **Benchmark**, bundling its inputs, generated images, optional denoising strips, and any recorded scores.
_Avoid_: job, session, output, experiment

### Execution

**Worker**:
A remote GPU endpoint that executes individual **Slot** generations and **Benchmark** scoring requests for the local workbench.
_Avoid_: server, host, tunnel, Colab, Cloudflare Worker
