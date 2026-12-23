"""CPU unit tests for hybrid prefix-caching stress probes, fail-closed FP32 oracle, and vLLM kwargs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen35_tpu_rl.config import load_config
from qwen35_tpu_rl.masked_lm_head import chunked_fp32_sequence_logprobs
from qwen35_tpu_rl.maxtext_sharding import build_rollout_vllm_kwargs
from qwen35_tpu_rl.prefix_cache_stress import (
    RolloutRecord,
    build_3628_interior_resume_workload,
    build_4038_prompt_switch_workload,
    build_4089_unique_prefix_workload,
    compute_parity_metrics,
    evaluate_3628_outputs,
    evaluate_4038_outputs,
    evaluate_4089_outputs,
    evaluate_post_sync_invalidation,
    format_markdown_summary,
    score_records_with_fp32_oracle,
)


class _ToyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [(b % 30) + 1 for b in text.encode("utf-8")] or [1]


class _ToyLinearModel:
    def __init__(self, scale: float = 0.2) -> None:
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(11), 3)
        self.embed = jax.random.normal(k1, (32, 8), dtype=jnp.float32) * scale
        self.proj = jax.random.normal(k2, (8, 8), dtype=jnp.float32) * scale
        self.lm_head = jax.random.normal(k3, (8, 32), dtype=jnp.float32) * scale

    def __call__(
        self,
        *,
        input_tokens: jax.Array,
        positions: jax.Array,
        cache: Any,
        attention_mask: Any,
        decoder_segment_ids: jax.Array,
        skip_lm_head: bool = False,
    ) -> tuple[jax.Array, None]:
        del positions, cache, attention_mask, decoder_segment_ids, skip_lm_head
        return jnp.tanh(self.embed[input_tokens] @ self.proj), None

    def compute_final_logits(self, hidden: jax.Array) -> jax.Array:
        return hidden @ self.lm_head


def test_build_rollout_vllm_kwargs_supports_retention_and_kv_overrides() -> None:
    cfg = load_config()
    r_cfg = cfg["rollout"]

    default_kw = build_rollout_vllm_kwargs(r_cfg, enable_prefix_caching=True)
    assert default_kw["enable_prefix_caching"] is True
    assert default_kw["prefix_cache_retention_interval"] == 64
    assert "num_gpu_blocks_override" not in default_kw

    override_kw = build_rollout_vllm_kwargs(
        r_cfg,
        enable_prefix_caching=True,
        prefix_cache_retention_interval=0,
        num_gpu_blocks_override=1024,
        max_num_batched_tokens=2048,
        block_size=16,
    )
    assert override_kw["prefix_cache_retention_interval"] == 0
    assert override_kw["num_gpu_blocks_override"] == 1024
    assert override_kw["max_num_batched_tokens"] == 2048
    assert override_kw["block_size"] == 16

    off_kw = build_rollout_vllm_kwargs(r_cfg, enable_prefix_caching=False, prefix_cache_retention_interval=64)
    assert off_kw["enable_prefix_caching"] is False
    assert "prefix_cache_retention_interval" not in off_kw

    with pytest.raises(ValueError, match="prefix_cache_retention_interval"):
        build_rollout_vllm_kwargs(r_cfg, enable_prefix_caching=True, prefix_cache_retention_interval=-1)


def test_compute_parity_metrics_fails_closed_on_nan_and_detects_drift() -> None:
    rec_good = RolloutRecord("ok", (1, 2, 3), (4, 5, 6), (-1.0, -2.0, -0.5), "ok")
    m_good = compute_parity_metrics([rec_good], [[-1.002, -1.999, -0.501]])
    assert m_good["passed"] is True
    assert m_good["num_nonfinite"] == 0
    assert m_good["ratio_in_band_frac"] == 1.0
    assert m_good["train_infer_kl"] is not None and m_good["train_infer_kl"] < 1e-4

    # Regression check for vllm-torchtpu#4708 NaN-masking bug: NaN must NEVER pass.
    rec_nan = RolloutRecord("nan_seq", (1, 2, 3), (4, 5, 6), (float("nan"), -2.0, -0.5), "!!!!")
    m_nan = compute_parity_metrics([rec_good, rec_nan], [[-1.0, -2.0, -0.5], [-1.0, -2.0, -0.5]])
    assert m_nan["passed"] is False
    assert m_nan["num_nonfinite"] == 1
    assert m_nan["num_sequences_with_nonfinite"] == 1
    assert m_nan["ratio_in_band_frac"] == 0.0
    assert m_nan["seq_tis_oob_099_101"] == 1
    assert m_nan["worst_sequences"][0]["probe_id"] == "nan_seq"

    # Large logprob drift (e.g. stale KV or unwritten GDN state) must fail both KL and band checks.
    rec_drift = RolloutRecord("drift", (1, 2, 3), (4, 5, 6), (-0.01, -0.02, -0.03), "wrong")
    m_drift = compute_parity_metrics([rec_drift], [[-4.0, -3.5, -2.5]])
    assert m_drift["passed"] is False
    assert m_drift["ratio_in_band_frac"] == 0.0
    assert m_drift["train_infer_kl"] is not None and m_drift["train_infer_kl"] > 0.5


def test_score_records_with_fp32_oracle_exact_position_alignment() -> None:
    model = _ToyLinearModel()
    prompt_a = (3, 7, 11, 15, 19)
    out_a = (2, 8, 14, 20)
    full_a = jnp.asarray([list(prompt_a) + list(out_a)], dtype=jnp.int32)
    ref_a = np.asarray(chunked_fp32_sequence_logprobs(model, full_a, chunk_size=4)[0], dtype=np.float64)
    true_out_lps_a = [float(ref_a[len(prompt_a) - 1 + i]) for i in range(len(out_a))]

    prompt_b = (5, 9, 13)
    out_b = (4, 10, 16, 22, 28)
    full_b = jnp.asarray([list(prompt_b) + list(out_b)], dtype=jnp.int32)
    ref_b = np.asarray(chunked_fp32_sequence_logprobs(model, full_b, chunk_size=4)[0], dtype=np.float64)
    true_out_lps_b = [float(ref_b[len(prompt_b) - 1 + i]) for i in range(len(out_b))]

    recs = [
        RolloutRecord("a", prompt_a, out_a, tuple(true_out_lps_a), "a"),
        RolloutRecord("b", prompt_b, out_b, tuple(true_out_lps_b), "b"),
        RolloutRecord("too_long", tuple(range(1, 25)), (1, 2, 3), (-1.0, -1.0, -1.0), "skip"),
    ]
    res = score_records_with_fp32_oracle(model, recs, bucket_len=16, batch_size=2, chunk_size=4, pad_id=0)
    assert res["overflow_tokens"] == 0
    assert len(res["skipped_over_bucket"]) == 1
    assert res["skipped_over_bucket"][0]["probe_id"] == "too_long"
    assert res["metrics"]["passed"] is True
    assert res["metrics"]["max_abs_lp_diff"] < 1e-5
    np.testing.assert_allclose(res["trainer_logprobs_by_id"]["a"], true_out_lps_a, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(res["trainer_logprobs_by_id"]["b"], true_out_lps_b, rtol=1e-5, atol=1e-6)


def test_probe_4038_workload_and_lost_input_detector() -> None:
    cases = build_4038_prompt_switch_workload(segments=2, long_block=6, short_block=4, post_switch_window=3)
    assert len(cases) == 2 * (6 + 4)
    assert sum(1 for c in cases if c.is_post_switch_window) == 3 * 3  # blocks 1, 2, 3 each have 3 window items

    records: list[RolloutRecord] = []
    for c in cases:
        if c.block_idx == 1 and c.pos_in_block == 0:
            text = "// No input provided. Please provide the postal address."
        elif c.block_idx == 2 and c.pos_in_block == 1:
            text = "Translated street name without tag"
        else:
            text = f"[{c.expected_marker}] King Fahd Street 12, Riyadh"
        records.append(RolloutRecord(c.case_id, (1, 2), (3, 4), (-0.1, -0.2), text))

    ev = evaluate_4038_outputs(cases, records)
    assert ev["num_switches"] == 3
    assert ev["lost_input_count"] == 1
    assert ev["post_switch_window_lost"] == 1
    assert ev["steady_state_lost"] == 0
    assert ev["lost_positions_in_block"] == [0]
    assert ev["missing_marker_count"] == 2
    assert ev["semantic_passed"] is False


def test_probe_3628_interior_vs_chunk_boundary_detection() -> None:
    tok = _ToyTokenizer()
    churn, seed_ids, cases = build_3628_interior_resume_workload(
        tok,
        seed_len=512,
        probe_lengths=(64, 128, 256, 384, 512),
        chunk_size=256,
        block_size=16,
        churn_count=5,
        churn_len=64,
    )
    assert len(churn) == 5
    assert all(len(p) == 64 for p in churn)
    assert len(seed_ids) == 512
    assert [c.is_chunk_boundary for c in cases] == [False, False, True, False, True]

    # Simulate #3628 failure mode: chunk ends pass, interior blocks emit '!!!!!!!!'
    records = [
        RolloutRecord(
            c.case_id,
            c.prompt_ids,
            (1, 2, 3),
            (-0.1, -0.2, -0.3) if c.is_chunk_boundary else (float("nan"), -0.1, -0.1),
            c.needle if c.is_chunk_boundary else "!!!!!!!!!!!!!!!!!!!!",
        )
        for c in cases
    ]
    ev = evaluate_3628_outputs(cases, records)
    assert ev["chunk_boundary_passed"] == 2
    assert ev["chunk_boundary_total"] == 2
    assert ev["interior_passed"] == 0
    assert ev["interior_total"] == 3
    assert ev["degenerate_gibberish_count"] == 3
    assert ev["nonfinite_lp_count"] == 3
    assert ev["semantic_passed"] is False


def test_probe_4089_unique_prefix_evaluator() -> None:
    cases = build_4089_unique_prefix_workload(num_concurrent=3, rounds=1, count_max=5)
    assert len(cases) == 3
    # Ensure prompts share no prefix
    assert len({c.user_prompt[:40] for c in cases}) == 3

    recs = [
        RolloutRecord(
            cases[0].case_id,
            (1,),
            (1, 2, 3, 4, 5, 6),
            (-0.1,) * 6,
            f"{cases[0].marker_word}\n1\n2\n3\n4\n5",
        ),
        RolloutRecord(cases[1].case_id, (1,), (1, 2), (-0.1, -0.2), "w1"),  # premature stop
        RolloutRecord(
            cases[2].case_id,
            (1,),
            tuple(range(1, 15)),
            (-0.1,) * 14,
            f"{cases[2].marker_word}\n1\n1\n2\n3\n5",  # garbled count
        ),
    ]
    ev = evaluate_4089_outputs(cases, recs)
    assert ev["correct"] == 1
    assert ev["failed"] == 2
    assert ev["premature_stop_count"] == 1
    assert ev["garbled_count"] == 1
    assert ev["semantic_passed"] is False


def test_post_sync_invalidation_and_dry_run_cli(tmp_path: Path) -> None:
    pre_ok = {"passed": True, "train_infer_kl": 0.0002, "ratio_in_band_frac": 0.999}
    post_ok = {"passed": True, "train_infer_kl": 0.0003, "ratio_in_band_frac": 0.998}
    post_stale = {"passed": False, "train_infer_kl": 0.42, "ratio_in_band_frac": 0.45}

    good = evaluate_post_sync_invalidation(pre_ok, post_ok, max_abs_shift_vs_w0=1.2)
    assert good["full_invalidation_verified"] is True

    stale = evaluate_post_sync_invalidation(pre_ok, post_stale, max_abs_shift_vs_w0=0.8)
    assert stale["weight_sensitivity_observed"] is True
    assert stale["full_invalidation_verified"] is False

    out_json = tmp_path / "dry.json"
    out_md = tmp_path / "dry.md"
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "bench_prefix_cache_stress.py"
    proc = subprocess.run(
        [sys.executable, str(script), "--dry-run", "--out", str(out_json), "--markdown-out", str(out_md)],
        check=True,
        capture_output=True,
        text=True,
    )
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["dry_run"] is True
    for k in ("probe_4038", "probe_3628", "probe_4089", "probe_post_sync"):
        assert k in doc["probes"]
    md = out_md.read_text(encoding="utf-8")
    assert "| `probe_4038` |" in md
    assert "| `probe_3628` |" in md
    assert "| `probe_post_sync` |" in md
    assert "**PASS**" in format_markdown_summary(doc)
    assert proc.returncode == 0
