"""Stage 1 from-scratch DDPM training, Noise Schedules, U-Net, and CPU/Worker DDIM sampling."""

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
    DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS,
    DdimSampleResult,
    DdpmError,
    DdpmExecutionTarget,
    DdpmRouteDecision,
    DdpmRouteErrorKind,
    DdpmSampleOptions,
    DdpmSlotRunInput,
    DdpmWorkerSampleRequest,
    DdpmWorkerSampleResult,
    DiscoveredCheckpoint,
    NoiseSchedule,
    ScratchCheckpointMeta,
    TrainingEpochSummary,
    TrainingSummary,
)
from daedalus.ddpm.remote import (
    compare_remote_checkpoints_and_save_run,
    sample_checkpoint_remote,
)
from daedalus.ddpm.routing import resolve_ddpm_execution_target
from daedalus.ddpm.sampler import (
    compare_checkpoints_and_save_run,
    parse_grid_spec,
    render_denoising_strip,
    sample_checkpoint,
    sample_ddim,
    save_ddpm_run,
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
from daedalus.ddpm.worker_io import resolve_worker_checkpoint_path, sample_checkpoint_mock
from daedalus.ddpm.worker_routes import (
    create_ddpm_worker_router,
    parse_ddpm_sample_request,
    parse_ddpm_sample_result,
    serialize_ddpm_sample_request,
    serialize_ddpm_sample_result,
)

__all__ = [
    "DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS",
    "DdimSampleResult",
    "DdpmError",
    "DdpmExecutionTarget",
    "DdpmRouteDecision",
    "DdpmRouteErrorKind",
    "DdpmSampleOptions",
    "DdpmSlotRunInput",
    "DdpmUNet",
    "DdpmWorkerSampleRequest",
    "DdpmWorkerSampleResult",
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
    "compare_remote_checkpoints_and_save_run",
    "count_parameters",
    "create_ddpm_worker_router",
    "ddim_reverse_step",
    "discover_checkpoints",
    "inspect_scratch_checkpoint",
    "load_ddpm_dataset",
    "load_scratch_checkpoint",
    "make_synthetic_dataset",
    "parse_ddpm_sample_request",
    "parse_ddpm_sample_result",
    "parse_grid_spec",
    "q_sample",
    "render_denoising_strip",
    "resolve_ddpm_execution_target",
    "resolve_device",
    "resolve_worker_checkpoint_path",
    "sample_checkpoint",
    "sample_checkpoint_mock",
    "sample_checkpoint_remote",
    "sample_ddim",
    "save_ddpm_run",
    "save_scratch_checkpoint",
    "select_strip_step_indices",
    "serialize_ddpm_sample_request",
    "serialize_ddpm_sample_result",
    "tensor_to_pil_grid",
    "train_ddpm",
    "train_ddpm_step",
]
