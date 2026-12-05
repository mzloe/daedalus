"""Stage 1 from-scratch DDPM training, Noise Schedules, U-Net, and CPU DDIM sampling."""

from __future__ import annotations

from daedalus.ddpm.checkpoint import (
    checkpoint_filename,
    discover_checkpoints,
    inspect_scratch_checkpoint,
    load_scratch_checkpoint,
    save_scratch_checkpoint,
)
from daedalus.ddpm.datasets import (
    ImageFolderDataset,
    TensorImageDataset,
    load_ddpm_dataset,
    make_synthetic_dataset,
)
from daedalus.ddpm.records import (
    DdimSampleResult,
    DdpmError,
    DiscoveredCheckpoint,
    NoiseSchedule,
    ScratchCheckpointMeta,
    TrainingEpochSummary,
    TrainingSummary,
)
from daedalus.ddpm.sampler import (
    compare_checkpoints_and_save_run,
    parse_grid_spec,
    render_denoising_strip,
    sample_checkpoint,
    sample_ddim,
    tensor_to_pil_grid,
)
from daedalus.ddpm.schedule import (
    build_ddim_timesteps,
    build_noise_schedule,
    ddim_reverse_step,
    q_sample,
    select_strip_step_indices,
)
from daedalus.ddpm.trainer import resolve_device, train_ddpm, train_ddpm_step
from daedalus.ddpm.unet import DdpmUNet, count_parameters

__all__ = [
    "DdimSampleResult",
    "DdpmError",
    "DdpmUNet",
    "DiscoveredCheckpoint",
    "ImageFolderDataset",
    "NoiseSchedule",
    "ScratchCheckpointMeta",
    "TensorImageDataset",
    "TrainingEpochSummary",
    "TrainingSummary",
    "build_ddim_timesteps",
    "build_noise_schedule",
    "checkpoint_filename",
    "compare_checkpoints_and_save_run",
    "count_parameters",
    "ddim_reverse_step",
    "discover_checkpoints",
    "inspect_scratch_checkpoint",
    "load_ddpm_dataset",
    "load_scratch_checkpoint",
    "make_synthetic_dataset",
    "parse_grid_spec",
    "q_sample",
    "render_denoising_strip",
    "resolve_device",
    "sample_checkpoint",
    "sample_ddim",
    "save_scratch_checkpoint",
    "select_strip_step_indices",
    "tensor_to_pil_grid",
    "train_ddpm",
    "train_ddpm_step",
]
