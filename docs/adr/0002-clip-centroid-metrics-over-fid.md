# CLIP alignment and style-centroid metrics over FID

We evaluate **Comparisons** and **Benchmarks** using CLIP text-image alignment and CLIP style centroid similarity (cosine similarity against a precomputed mean CLIP image embedding of 16–32 reference dataset images per **Style Adapter**) instead of Fréchet Inception Distance (FID). Computing statistically reliable FID requires generating hundreds to thousands of high-resolution images per **Slot**, which exceeds free Colab T4 session limits; CLIP alignment and style centroid similarity run in seconds on a compact fixed prompt suite while directly capturing the trade-off between prompt adherence and style strength.

## Considered Options

- **FID / KID**: Standard academic distribution metrics, but too compute-heavy on free Colab T4 for multi-slot SDXL 1.0 comparisons.
- **Visual inspection only**: Fast, but lacks quantitative tables and charts for reproducible comparison and course evaluation.

## Consequences

- Each **Style Adapter** stores a tiny precomputed reference centroid vector alongside its dataset metadata.
- Evaluation runs fast enough to execute interactively or over a 10–20 prompt benchmark suite within a single free Colab session.
