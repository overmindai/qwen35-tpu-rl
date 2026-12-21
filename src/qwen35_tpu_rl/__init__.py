"""Single-host TPU v6e-8 utilities for full-weight FP32 multi-turn RL on hybrid GDN/attention models."""

from qwen35_tpu_rl.config import load_config
from qwen35_tpu_rl.masked_lm_head import (
    build_packed_batch,
    chunked_fp32_sequence_logprobs,
    masked_fp32_sequence_logprobs,
    preshard_optimizer_on_mesh,
    save_nnx_params_orbax,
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
    "build_packed_batch",
    "chunked_fp32_sequence_logprobs",
    "load_config",
    "masked_fp32_sequence_logprobs",
    "parse_session_id",
    "parse_sse_assistant_message",
    "preshard_optimizer_on_mesh",
    "sanitize_openai_payload",
    "save_nnx_params_orbax",
    "trajectory_item_to_segment",
    "validate_segment",
    "write_segments_parquet",
]
