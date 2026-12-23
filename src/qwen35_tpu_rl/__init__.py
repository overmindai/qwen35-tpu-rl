"""Single-host TPU v6e-8 utilities for full-weight FP32 multi-turn RL on hybrid GDN/attention models."""

from qwen35_tpu_rl.config import load_config
from qwen35_tpu_rl.masked_lm_head import (
    build_packed_batch,
    chunked_fp32_sequence_logprobs,
    delete_jax_tree,
    masked_fp32_sequence_logprobs,
    offload_optimizer_state_to_host,
    preshard_optimizer_on_mesh,
    restore_optimizer_state_from_host,
    save_nnx_params_orbax,
)
from qwen35_tpu_rl.prefix_cache_stress import (
    RolloutRecord,
    compute_parity_metrics,
    format_markdown_summary,
    score_records_with_fp32_oracle,
)
from qwen35_tpu_rl.schemas import (
    parse_session_id,
    parse_sse_assistant_message,
    sanitize_openai_payload,
    trajectory_item_to_segment,
    validate_segment,
    write_segments_parquet,
)

__all__ = [
    "RolloutRecord",
    "build_packed_batch",
    "chunked_fp32_sequence_logprobs",
    "compute_parity_metrics",
    "delete_jax_tree",
    "format_markdown_summary",
    "load_config",
    "masked_fp32_sequence_logprobs",
    "offload_optimizer_state_to_host",
    "parse_session_id",
    "parse_sse_assistant_message",
    "preshard_optimizer_on_mesh",
    "restore_optimizer_state_from_host",
    "sanitize_openai_payload",
    "save_nnx_params_orbax",
    "score_records_with_fp32_oracle",
    "trajectory_item_to_segment",
    "validate_segment",
    "write_segments_parquet",
]
