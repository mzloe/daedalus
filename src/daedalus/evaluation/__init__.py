"""Quantitative CLIP Benchmark engine, replaceable scorers, and Worker `/v1/score` routes."""

from daedalus.evaluation.engine import (
    benchmark_outcome_to_manifest,
    find_missing_suite_centroids,
    load_suite_centroids,
    resolve_centroid_base_dir,
    run_benchmark,
    run_benchmark_stream,
    save_benchmark_outcome,
)
from daedalus.evaluation.metrics import (
    aggregate_benchmark_scores,
    combine_weighted_centroids,
    cosine_similarity,
    format_benchmark_ranking_table,
    resolve_benchmark_slots,
    select_benchmark_slots,
)
from daedalus.evaluation.records import (
    BenchmarkCellResult,
    BenchmarkProgressEvent,
    BenchmarkRunOutcome,
    BenchmarkSlotAggregate,
    ClipScorer,
    ClipScoreRequest,
    ClipScoreResult,
    EvaluationError,
    ScoreWorkerPoolExhaustedError,
)
from daedalus.evaluation.scorers import (
    DEFAULT_SCORE_TIMEOUT_SECONDS,
    MockClipScorer,
    OpenClipScorer,
    RemoteWorkerClipScorer,
    probe_openclip_availability,
)
from daedalus.evaluation.worker_routes import (
    create_score_router,
    parse_score_request_payload,
    parse_score_result_payload,
    serialize_score_request,
    serialize_score_result,
)

__all__ = [
    "DEFAULT_SCORE_TIMEOUT_SECONDS",
    "BenchmarkCellResult",
    "BenchmarkProgressEvent",
    "BenchmarkRunOutcome",
    "BenchmarkSlotAggregate",
    "ClipScoreRequest",
    "ClipScoreResult",
    "ClipScorer",
    "EvaluationError",
    "MockClipScorer",
    "OpenClipScorer",
    "RemoteWorkerClipScorer",
    "ScoreWorkerPoolExhaustedError",
    "aggregate_benchmark_scores",
    "benchmark_outcome_to_manifest",
    "combine_weighted_centroids",
    "cosine_similarity",
    "create_score_router",
    "find_missing_suite_centroids",
    "format_benchmark_ranking_table",
    "load_suite_centroids",
    "parse_score_request_payload",
    "parse_score_result_payload",
    "probe_openclip_availability",
    "resolve_benchmark_slots",
    "resolve_centroid_base_dir",
    "run_benchmark",
    "run_benchmark_stream",
    "save_benchmark_outcome",
    "select_benchmark_slots",
    "serialize_score_request",
    "serialize_score_result",
]
