"""Stage 1 from-scratch DDPM training, Noise Schedules, U-Net, and unified DDIM sampling."""

from __future__ import annotations

from daedalus.ddpm.checkpoint import (
    discover_checkpoints,
    inspect_scratch_checkpoint,
    load_scratch_checkpoint,
    resolve_checkpoint_base_dir,
    resolve_worker_checkpoint_path,
    save_scratch_checkpoint,
)
from daedalus.ddpm.datasets import ImageFolderDataset, make_synthetic_dataset
from daedalus.ddpm.records import (
    DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS,
    DdimSampleResult,
    DdpmError,
    DdpmExecutionTarget,
    DdpmRouteDecision,
    DdpmRouteErrorKind,
    DdpmSampleOptions,
    DdpmSampler,
    DdpmWorkerSampleRequest,
    DdpmWorkerSampleResult,
    DiscoveredCheckpoint,
    NoiseSchedule,
    ScratchCheckpointMeta,
    TrainingEpochSummary,
    TrainingSummary,
)
from daedalus.ddpm.sampler import (
    LocalDdpmSampler,
    MockDdpmSampler,
    RemoteDdpmSampler,
    compare_checkpoints_and_save_run,
    parse_grid_spec,
    resolve_ddpm_execution_target,
    sample_checkpoint,
    sample_checkpoint_mock,
    sample_checkpoint_remote,
    sample_checkpoints_and_save_run,
    sample_ddim,
)
from daedalus.ddpm.schedule import (
    build_ddim_timesteps,
    build_noise_schedule,
    ddim_reverse_step,
    q_sample,
)
from daedalus.ddpm.trainer import train_ddpm, train_ddpm_step
from daedalus.ddpm.unet import DdpmUNet, count_parameters
from daedalus.ddpm.worker_routes import (
    create_ddpm_worker_router,
    parse_ddpm_sample_request,
    parse_ddpm_sample_result,
)

__all__ = [
    "DEFAULT_DDPM_WORKER_TIMEOUT_SECONDS",
    "DdimSampleResult",
    "DdpmError",
    "DdpmExecutionTarget",
    "DdpmRouteDecision",
    "DdpmRouteErrorKind",
    "DdpmSampleOptions",
    "DdpmSampler",
    "DdpmUNet",
    "DdpmWorkerSampleRequest",
    "DdpmWorkerSampleResult",
    "DiscoveredCheckpoint",
    "ImageFolderDataset",
    "LocalDdpmSampler",
    "MockDdpmSampler",
    "NoiseSchedule",
    "RemoteDdpmSampler",
    "ScratchCheckpointMeta",
    "TrainingEpochSummary",
    "TrainingSummary",
    "build_ddim_timesteps",
    "build_noise_schedule",
    "compare_checkpoints_and_save_run",
    "count_parameters",
    "create_ddpm_worker_router",
    "ddim_reverse_step",
    "discover_checkpoints",
    "inspect_scratch_checkpoint",
    "load_scratch_checkpoint",
    "make_synthetic_dataset",
    "parse_ddpm_sample_request",
    "parse_ddpm_sample_result",
    "parse_grid_spec",
    "q_sample",
    "resolve_checkpoint_base_dir",
    "resolve_ddpm_execution_target",
    "resolve_worker_checkpoint_path",
    "sample_checkpoint",
    "sample_checkpoint_mock",
    "sample_checkpoint_remote",
    "sample_checkpoints_and_save_run",
    "sample_ddim",
    "save_scratch_checkpoint",
    "train_ddpm",
    "train_ddpm_step",
]
