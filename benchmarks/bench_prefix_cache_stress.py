"""TPU v6e-8 Prefix-Caching Stress & FP32 Oracle Parity Suite.

Targets the four open hybrid-attention prefix-caching failure surfaces on
`MaxTextForCausalLM` + `tpu-inference@56fa4c60` (tracked in `AI-Hypercomputer/maxtext#6756`):
  - `4038`: Same-step prefix hits under KV cache pressure + system-prompt switching
  - `3628`: Unwritten GDN checkpoint resume on interior boundaries (`retention_interval` 64 vs 0)
  - `4089`: Concurrent unique-prefix long decodes (0% cache hit) cross-request corruption
  - `post_sync`: Post-`update_params` cache invalidation certified against FP32 trainer at `W1`

Usage:
  # Offline CPU end-to-end smoke test (zero TPU required):
  uv run --extra jax-cpu python benchmarks/bench_prefix_cache_stress.py --dry-run

  # Live TPU single-boot stress check (KV pressure + retention=64):
  python benchmarks/bench_prefix_cache_stress.py \
    --preset quick-exp2 --retention-interval 64 \
    --out results/pc_stress_ret64.json --markdown-out results/pc_stress_ret64.md

  # Live TPU isolated subprocess A/B ablation (retention_interval=64 vs 0, optional PC=OFF):
  python benchmarks/bench_prefix_cache_stress.py \
    --preset quick-exp2 --compare-retention-intervals 64,0 --include-pc-off \
    --out results/pc_stress_ablation.json --markdown-out results/pc_stress_ablation.md
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from qwen35_tpu_rl.config import load_config
from qwen35_tpu_rl.maxtext_sharding import (
    boot_maxtext_vllm_rollout,
    configure_jax_xla_cache,
    read_prefix_cache_metrics,
    release_rollout_verified,
    snapshot_hbm_gb,
    stop_rollout,
)
from qwen35_tpu_rl.prefix_cache_stress import (
    DEFAULT_MAX_TRAIN_INFER_KL,
    DEFAULT_MIN_RATIO_IN_BAND,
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

ALL_PROBES = ("4038", "3628", "4089", "post_sync")


def _format_chat_prompt(
    tokenizer: Any,
    messages: Sequence[dict[str, str]],
    *,
    enable_thinking: bool = False,
) -> list[int]:
    """Render messages via Qwen chat template when available, else clean deterministic fallback."""
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            rendered = tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
            if isinstance(rendered, list):
                return [int(x) for x in rendered]
        except TypeError:
            rendered = tokenizer.apply_chat_template(
                list(messages),
                tokenize=True,
                add_generation_prompt=True,
            )
            if isinstance(rendered, list):
                return [int(x) for x in rendered]
    joined = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"
    return [int(x) for x in tokenizer.encode(joined, add_special_tokens=False)]


def _pc_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    q = max(0.0, after.get("vllm:prefix_cache_queries", 0.0) - before.get("vllm:prefix_cache_queries", 0.0))
    h = max(0.0, after.get("vllm:prefix_cache_hits", 0.0) - before.get("vllm:prefix_cache_hits", 0.0))
    return {
        "queries_delta": q,
        "hits_delta": h,
        "hit_rate": round(h / q, 4) if q > 0.0 else 0.0,
    }


def _generate_batch_records(
    rollout: Any,
    rollout_cfg: Any,
    tokenizer: Any,
    *,
    probe_ids: Sequence[str],
    prompts: Sequence[Sequence[int]],
    metadatas: Sequence[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    top_p: float = 1.0,
    server_mode: bool = False,
    concurrency: int = 32,
    stagger_s: float = 0.0,
) -> list[RolloutRecord]:
    """Execute prompts in batched mode or concurrent server_mode and capture exact TITO records."""
    cfg = dataclasses.replace(
        rollout_cfg,
        max_tokens_to_generate=int(max_tokens),
        temperature=float(temperature),
        top_p=float(top_p),
        return_logprobs=True,
    )

    def _to_record(
        pid: str, p_ids: Sequence[int], out_toks: Sequence[int], out_lps: Sequence[float], meta: dict[str, Any]
    ) -> RolloutRecord:
        toks_t = tuple(int(x) for x in out_toks)
        lps_t = tuple(float(x) for x in out_lps)
        text = tokenizer.decode(list(toks_t), skip_special_tokens=True) if hasattr(tokenizer, "decode") else ""
        finish = "length" if len(toks_t) >= int(max_tokens) else "stop"
        return RolloutRecord(
            probe_id=pid,
            prompt_ids=tuple(int(x) for x in p_ids),
            output_ids=toks_t,
            sampler_logprobs=lps_t,
            output_text=str(text),
            finish_reason=finish,
            metadata=dict(meta),
        )

    if not server_mode:
        prompt_lists = [list(p) for p in prompts]
        out = rollout.generate(None, rollout_config=cfg, prompt_token_ids=prompt_lists)
        out_tokens = out.tokens or []
        out_lps = out.logprobs or [[] for _ in out_tokens]
        return [
            _to_record(pid, p, t, lp, m)
            for pid, p, t, lp, m in zip(probe_ids, prompts, out_tokens, out_lps, metadatas, strict=True)
        ]

    # Concurrent single-request submissions (server_mode=True) with optional stagger.
    def _one(idx: int) -> RolloutRecord:
        if stagger_s > 0.0 and idx > 0:
            time.sleep(stagger_s * idx)
        out = rollout.generate(None, rollout_config=cfg, prompt_token_ids=[list(prompts[idx])])
        toks = out.tokens[0] if out.tokens else []
        lps = out.logprobs[0] if out.logprobs else []
        return _to_record(probe_ids[idx], prompts[idx], toks, lps, metadatas[idx])

    max_workers = max(1, min(int(concurrency), len(prompts)))
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_one, range(len(prompts))))


def _run_probe_4038(
    rollout: Any,
    rollout_cfg: Any,
    tokenizer: Any,
    *,
    segments: int,
    long_block: int,
    short_block: int,
    concurrency: int,
    server_mode: bool,
    max_tokens: int = 96,
) -> tuple[dict[str, Any], list[RolloutRecord]]:
    """Run alternating LONG/SHORT prompt-switch blocks to stress RPA v3 same-step prefix hits."""
    cases = build_4038_prompt_switch_workload(
        segments=segments,
        long_block=long_block,
        short_block=short_block,
        prefix_repeat=2,
        post_switch_window=16,
    )
    pc_before = read_prefix_cache_metrics(rollout)
    t0 = time.perf_counter()

    # Group by block so each prompt-switch boundary hits the engine as one concurrent wave.
    blocks: dict[int, list[Any]] = {}
    for c in cases:
        blocks.setdefault(c.block_idx, []).append(c)

    all_records: list[RolloutRecord] = []
    for block_idx in sorted(blocks):
        block_cases = blocks[block_idx]
        # Submit in chunks of `concurrency` so every switch starts with a full concurrent burst.
        for start in range(0, len(block_cases), max(1, concurrency)):
            chunk = block_cases[start : start + max(1, concurrency)]
            prompts = [
                _format_chat_prompt(
                    tokenizer,
                    [
                        {"role": "system", "content": c.system_prompt},
                        {"role": "user", "content": c.user_prompt},
                    ],
                    enable_thinking=False,
                )
                for c in chunk
            ]
            metas = [
                {
                    "block_idx": c.block_idx,
                    "pos_in_block": c.pos_in_block,
                    "is_post_switch_window": c.is_post_switch_window,
                    "expected_marker": c.expected_marker,
                }
                for c in chunk
            ]
            recs = _generate_batch_records(
                rollout,
                rollout_cfg,
                tokenizer,
                probe_ids=[c.case_id for c in chunk],
                prompts=prompts,
                metadatas=metas,
                max_tokens=max_tokens,
                temperature=0.0,
                top_p=1.0,
                server_mode=server_mode,
                concurrency=concurrency,
            )
            all_records.extend(recs)

    wall_s = round(time.perf_counter() - t0, 3)
    pc_after = read_prefix_cache_metrics(rollout)
    semantic = evaluate_4038_outputs(cases, all_records)
    return (
        {
            "wall_s": wall_s,
            "prefix_cache": _pc_delta(pc_before, pc_after),
            "semantic": semantic,
        },
        all_records,
    )


def _run_probe_3628(
    rollout: Any,
    rollout_cfg: Any,
    tokenizer: Any,
    *,
    seed_len: int,
    chunk_size: int,
    block_size: int,
    churn_count: int,
    churn_len: int,
    server_mode: bool,
    concurrency: int,
) -> tuple[dict[str, Any], list[RolloutRecord], list[Any]]:
    """Churn compact Mamba pool, seed long prompt, then probe interior vs chunk-end resumes."""
    probe_lengths = tuple(L for L in (256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096) if L <= seed_len)
    churn_prompts, seed_ids, probe_cases = build_3628_interior_resume_workload(
        tokenizer,
        seed_len=seed_len,
        probe_lengths=probe_lengths,
        chunk_size=chunk_size,
        block_size=block_size,
        churn_count=churn_count,
        churn_len=churn_len,
    )
    t0 = time.perf_counter()

    # Phase 1: Churn the compact Mamba slot pool so recycled slots hold stale non-zero states.
    churn_cfg = dataclasses.replace(
        rollout_cfg, max_tokens_to_generate=4, temperature=0.0, top_p=1.0, return_logprobs=False
    )
    churn_step = max(1, min(32, concurrency))
    for start in range(0, len(churn_prompts), churn_step):
        batch = churn_prompts[start : start + churn_step]
        rollout.generate(None, rollout_config=churn_cfg, prompt_token_ids=batch)

    # Phase 2: Seed the long prompt (prefills in `max_num_batched_tokens` chunks).
    pc_before_seed = read_prefix_cache_metrics(rollout)
    seed_cfg = dataclasses.replace(
        rollout_cfg, max_tokens_to_generate=16, temperature=0.0, top_p=1.0, return_logprobs=False
    )
    rollout.generate(None, rollout_config=seed_cfg, prompt_token_ids=[seed_ids])
    pc_after_seed = read_prefix_cache_metrics(rollout)

    # Phase 3: Run truncated-prefix probes in DESCENDING length order so shorter probes cannot
    # write checkpoints at interior boundaries ahead of longer probes.
    ordered_cases = sorted(probe_cases, key=lambda c: c.prefix_len, reverse=True)
    probe_records: list[RolloutRecord] = []
    per_len_pc: dict[str, dict[str, float]] = {}
    for c in ordered_cases:
        pc_b = read_prefix_cache_metrics(rollout)
        recs = _generate_batch_records(
            rollout,
            rollout_cfg,
            tokenizer,
            probe_ids=[c.case_id],
            prompts=[c.prompt_ids],
            metadatas=[
                {
                    "prefix_len": c.prefix_len,
                    "block_idx": c.block_idx,
                    "is_chunk_boundary": c.is_chunk_boundary,
                    "is_retention_multiple_64": c.is_retention_multiple_64,
                }
            ],
            max_tokens=32,
            temperature=0.0,
            top_p=1.0,
            server_mode=server_mode,
            concurrency=1,
        )
        pc_a = read_prefix_cache_metrics(rollout)
        per_len_pc[c.case_id] = _pc_delta(pc_b, pc_a)
        probe_records.extend(recs)

    wall_s = round(time.perf_counter() - t0, 3)
    pc_after_probes = read_prefix_cache_metrics(rollout)
    return (
        {
            "wall_s": wall_s,
            "churn_prompts_run": len(churn_prompts),
            "seed_len": len(seed_ids),
            "prefix_cache_seed": _pc_delta(pc_before_seed, pc_after_seed),
            "prefix_cache_probes": _pc_delta(pc_after_seed, pc_after_probes),
            "per_length_prefix_cache": per_len_pc,
        },
        probe_records,
        probe_cases,
    )


def _run_probe_4089(
    rollout: Any,
    rollout_cfg: Any,
    tokenizer: Any,
    *,
    num_concurrent: int,
    rounds: int,
    count_max: int,
    server_mode: bool,
    stagger_s: float,
) -> tuple[dict[str, Any], list[RolloutRecord]]:
    """Run unique-prefix concurrent long-decode counting rounds (tpu-inference#4089 repro)."""
    cases = build_4089_unique_prefix_workload(
        num_concurrent=num_concurrent,
        rounds=rounds,
        count_max=count_max,
    )
    pc_before = read_prefix_cache_metrics(rollout)
    t0 = time.perf_counter()
    max_tokens = max(256, int(count_max * 5))

    by_round: dict[int, list[Any]] = {}
    for c in cases:
        by_round.setdefault(c.round_idx, []).append(c)

    all_records: list[RolloutRecord] = []
    for r_idx in sorted(by_round):
        r_cases = by_round[r_idx]
        prompts = [
            _format_chat_prompt(
                tokenizer,
                [{"role": "user", "content": c.user_prompt}],
                enable_thinking=False,
            )
            for c in r_cases
        ]
        metas = [{"round_idx": c.round_idx, "req_idx": c.req_idx, "marker_word": c.marker_word} for c in r_cases]
        recs = _generate_batch_records(
            rollout,
            rollout_cfg,
            tokenizer,
            probe_ids=[c.case_id for c in r_cases],
            prompts=prompts,
            metadatas=metas,
            max_tokens=max_tokens,
            temperature=0.0,
            top_p=1.0,
            server_mode=server_mode,
            concurrency=num_concurrent,
            stagger_s=stagger_s if server_mode else 0.0,
        )
        all_records.extend(recs)

    wall_s = round(time.perf_counter() - t0, 3)
    pc_after = read_prefix_cache_metrics(rollout)
    semantic = evaluate_4089_outputs(cases, all_records)
    return (
        {
            "wall_s": wall_s,
            "num_concurrent": num_concurrent,
            "rounds": rounds,
            "count_max": count_max,
            "prefix_cache": _pc_delta(pc_before, pc_after),
            "semantic": semantic,
        },
        all_records,
    )


def _collect_post_sync_shared_batch(
    rollout: Any,
    rollout_cfg: Any,
    tokenizer: Any,
    *,
    tag: str,
    batch_size: int = 8,
    server_mode: bool = False,
) -> tuple[dict[str, float], list[RolloutRecord]]:
    shared_sys = (
        "You are a deterministic verification engine. "
        + ("Protocol reference line for post-weight-sync prefix invalidation check. " * 20)
    )
    prompts = [
        _format_chat_prompt(
            tokenizer,
            [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": f"Item {i:02d}: compute {100 + i} + {200 + i} and briefly state result."},
            ],
            enable_thinking=False,
        )
        for i in range(batch_size)
    ]
    # Warm shared prefix with request 0 first, then send full batch so cache hits are guaranteed.
    pc_b = read_prefix_cache_metrics(rollout)
    warm_cfg = dataclasses.replace(
        rollout_cfg, max_tokens_to_generate=16, temperature=0.0, top_p=1.0, return_logprobs=False
    )
    rollout.generate(None, rollout_config=warm_cfg, prompt_token_ids=[prompts[0]])
    recs = _generate_batch_records(
        rollout,
        rollout_cfg,
        tokenizer,
        probe_ids=[f"post_sync_{tag}_{i:02d}" for i in range(batch_size)],
        prompts=prompts,
        metadatas=[{"tag": tag, "idx": i} for i in range(batch_size)],
        max_tokens=48,
        temperature=0.0,
        top_p=1.0,
        server_mode=server_mode,
        concurrency=batch_size,
    )
    pc_a = read_prefix_cache_metrics(rollout)
    return _pc_delta(pc_b, pc_a), recs


def _select_oracle_subset(records: Sequence[RolloutRecord], max_records: int) -> list[RolloutRecord]:
    """Prioritize post-switch danger-window or failed records while capping FP32 oracle cost."""
    if len(records) <= max_records:
        return list(records)
    priority = [r for r in records if r.metadata.get("is_post_switch_window")]
    rest = [r for r in records if not r.metadata.get("is_post_switch_window")]
    chosen = priority[: max_records // 2]
    remaining = max_records - len(chosen)
    chosen.extend(rest[:remaining])
    if len(chosen) < max_records:
        chosen.extend(priority[len(chosen) : max_records])
    return chosen[:max_records]


def _run_dry_run(probes: Sequence[str]) -> dict[str, Any]:
    """Run full pipeline offline on CPU with a deterministic toy JAX FP32 model and mock rollout."""
    import jax
    import jax.numpy as jnp

    from qwen35_tpu_rl.masked_lm_head import chunked_fp32_sequence_logprobs

    class _MockTokenizer:
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            del add_special_tokens
            # Deterministic byte-level encoding mapped into toy vocab [1, 31].
            toks = [(b % 30) + 1 for b in text.encode("utf-8")]
            return toks or [1]

        def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return " ".join(str(x) for x in ids)

    class _ToyModel:
        def __init__(self, scale: float = 0.2) -> None:
            k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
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

    tok = _MockTokenizer()
    model = _ToyModel()

    def _mock_record(pid: str, prompt_ids: Sequence[int], text: str, meta: dict[str, Any]) -> RolloutRecord:
        p = tuple(int(x) for x in prompt_ids[:64])
        o = tuple(int(x) for x in tok.encode(text)[:16])
        full = jnp.asarray([list(p) + list(o)], dtype=jnp.int32)
        all_lp = np.asarray(chunked_fp32_sequence_logprobs(model, full, chunk_size=16)[0], dtype=np.float64)
        start = len(p) - 1
        samp_lps = tuple(float(all_lp[start + i]) + 0.001 for i in range(len(o)))
        return RolloutRecord(
            probe_id=pid,
            prompt_ids=p,
            output_ids=o,
            sampler_logprobs=samp_lps,
            output_text=text,
            finish_reason="stop",
            metadata=meta,
        )

    probe_out: dict[str, Any] = {}
    if "4038" in probes:
        c4038 = build_4038_prompt_switch_workload(segments=2, long_block=4, short_block=2, post_switch_window=2)
        r4038 = [
            _mock_record(
                c.case_id,
                tok.encode(c.system_prompt + c.user_prompt),
                f"[{c.expected_marker}] English rendering",
                {
                    "block_idx": c.block_idx,
                    "pos_in_block": c.pos_in_block,
                    "is_post_switch_window": c.is_post_switch_window,
                },
            )
            for c in c4038
        ]
        orc = score_records_with_fp32_oracle(model, r4038, bucket_len=128, batch_size=2, chunk_size=16, pad_id=0)
        probe_out["probe_4038"] = {
            "wall_s": 0.01,
            "semantic": evaluate_4038_outputs(c4038, r4038),
            "fp32_oracle": {"metrics": orc["metrics"], "overflow_tokens": orc["overflow_tokens"]},
        }

    if "3628" in probes:
        _, _, c3628 = build_3628_interior_resume_workload(
            tok,
            seed_len=256,
            probe_lengths=(64, 128, 192, 256),
            chunk_size=128,
            block_size=16,
            churn_count=4,
            churn_len=32,
        )
        r3628 = [_mock_record(c.case_id, c.prompt_ids, c.needle, {"prefix_len": c.prefix_len}) for c in c3628]
        orc = score_records_with_fp32_oracle(model, r3628, bucket_len=128, batch_size=2, chunk_size=16, pad_id=0)
        probe_out["probe_3628"] = {
            "wall_s": 0.01,
            "semantic": evaluate_3628_outputs(c3628, r3628),
            "fp32_oracle": {"metrics": orc["metrics"], "overflow_tokens": orc["overflow_tokens"]},
        }

    if "4089" in probes:
        c4089 = build_4089_unique_prefix_workload(num_concurrent=2, rounds=1, count_max=5)
        r4089 = [
            _mock_record(
                c.case_id,
                tok.encode(c.user_prompt),
                f"{c.marker_word}\n1\n2\n3\n4\n5",
                {"round_idx": c.round_idx, "req_idx": c.req_idx},
            )
            for c in c4089
        ]
        orc = score_records_with_fp32_oracle(model, r4089, bucket_len=128, batch_size=2, chunk_size=16, pad_id=0)
        probe_out["probe_4089"] = {
            "wall_s": 0.01,
            "semantic": evaluate_4089_outputs(c4089, r4089),
            "fp32_oracle": {"metrics": orc["metrics"], "overflow_tokens": orc["overflow_tokens"]},
        }

    if "post_sync" in probes:
        pre_r = [_mock_record("pre_0", tok.encode("shared prefix prompt"), "result 300", {"tag": "pre"})]
        pre_orc = score_records_with_fp32_oracle(model, pre_r, bucket_len=128, batch_size=2, chunk_size=16, pad_id=0)
        model_w1 = _ToyModel(scale=0.25)
        full = jnp.asarray([list(pre_r[0].prompt_ids) + list(pre_r[0].output_ids)], dtype=jnp.int32)
        lp_w1 = np.asarray(chunked_fp32_sequence_logprobs(model_w1, full, chunk_size=16)[0], dtype=np.float64)
        st = len(pre_r[0].prompt_ids) - 1
        post_lps = tuple(float(lp_w1[st + i]) + 0.001 for i in range(len(pre_r[0].output_ids)))
        post_r = [dataclasses.replace(pre_r[0], probe_id="post_0", sampler_logprobs=post_lps)]
        post_orc = score_records_with_fp32_oracle(
            model_w1, post_r, bucket_len=128, batch_size=2, chunk_size=16, pad_id=0
        )
        shift = float(np.max(np.abs(np.asarray(post_lps) - np.asarray(pre_r[0].sampler_logprobs))))
        probe_out["probe_post_sync"] = {
            "invalidation": evaluate_post_sync_invalidation(
                pre_orc["metrics"], post_orc["metrics"], max_abs_shift_vs_w0=shift, perturbation_delta=5e-3
            )
        }

    return {
        "dry_run": True,
        "environment": {
            "model": "toy-cpu-dry-run",
            "maxtext_sha": "ff317a9e8767",
            "tpu_inference_sha": "56fa4c606983",
            "vllm_sha": "4a1620a09aba",
            "layout": "dry_run",
            "enable_prefix_caching": True,
            "prefix_cache_retention_interval": 64,
            "num_gpu_blocks_override": None,
            "server_mode": False,
        },
        "probes": probe_out,
    }


def _run_live_single_boot(args: argparse.Namespace, cfg: dict[str, Any], probes: Sequence[str]) -> dict[str, Any]:
    """Execute selected probes + FP32 oracle scoring in one isolated TPU boot."""
    import jax
    import jax.numpy as jnp
    from flax import nnx

    configure_jax_xla_cache(cfg)
    hf_dir = Path(cfg["paths"]["hf_model_dir"])
    orbax_items = str(cfg["paths"]["orbax_items_path"])
    stack = cfg["runtime_stack"]
    eff_retention = (
        int(cfg["rollout"]["prefix_cache_retention_interval"])
        if args.retention_interval is None
        else int(args.retention_interval)
    )
    eff_block_size = args.block_size or 16
    if args.num_gpu_blocks_override is not None:
        min_blocks = (args.max_model_len + eff_block_size - 1) // eff_block_size
        if args.num_gpu_blocks_override < min_blocks:
            raise ValueError(
                f"num_gpu_blocks_override={args.num_gpu_blocks_override} is smaller than "
                f"ceil(max_model_len / block_size)={min_blocks} "
                f"(max_model_len={args.max_model_len}, block_size={eff_block_size})"
            )

    rollout, actor_model, _, tokenizer, rollout_cfg, mesh = boot_maxtext_vllm_rollout(
        cfg,
        hf_dir,
        orbax_items,
        layout_name=args.layout,
        enable_prefix_caching=args.enable_pc,
        hbm_utilization=args.hbm_util,
        trainer_weight_dtype="float32",
        server_mode=args.server_mode,
        create_optimizer_first=False,
        prefix_cache_retention_interval=eff_retention if args.enable_pc else None,
        num_gpu_blocks_override=args.num_gpu_blocks_override,
        max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        block_size=args.block_size,
    )

    pad_id = int(getattr(tokenizer, "pad_token_id", None) or 248044)
    probe_results: dict[str, Any] = {}
    records_for_w0_oracle: dict[str, list[RolloutRecord]] = {}
    cases_3628: list[Any] = []
    pre_sync_recs: list[RolloutRecord] = []

    try:
        # Phase 1: Collect all rollout records on live vLLM at initial weights W0.
        if "4038" in probes:
            res_4038, recs_4038 = _run_probe_4038(
                rollout,
                rollout_cfg,
                tokenizer,
                segments=args.segments_4038,
                long_block=args.long_4038,
                short_block=args.short_4038,
                concurrency=args.concurrency_4038,
                server_mode=args.server_mode,
            )
            probe_results["probe_4038"] = res_4038
            records_for_w0_oracle["probe_4038"] = _select_oracle_subset(recs_4038, args.oracle_max_samples)

        if "3628" in probes:
            res_3628, recs_3628, cases_3628 = _run_probe_3628(
                rollout,
                rollout_cfg,
                tokenizer,
                seed_len=args.seed_len_3628,
                chunk_size=args.max_num_batched_tokens or 2048,
                block_size=eff_block_size,
                churn_count=args.churn_count_3628,
                churn_len=args.churn_len_3628,
                server_mode=args.server_mode,
                concurrency=args.concurrency_4038,
            )
            probe_results["probe_3628"] = res_3628
            records_for_w0_oracle["probe_3628"] = recs_3628

        if "4089" in probes:
            res_4089, recs_4089 = _run_probe_4089(
                rollout,
                rollout_cfg,
                tokenizer,
                num_concurrent=args.concurrency_4089,
                rounds=args.rounds_4089,
                count_max=args.count_max_4089,
                server_mode=args.server_mode,
                stagger_s=args.stagger_4089_s,
            )
            probe_results["probe_4089"] = res_4089
            records_for_w0_oracle["probe_4089"] = _select_oracle_subset(recs_4089, args.oracle_max_samples)

        if "post_sync" in probes:
            pre_pc, pre_sync_recs = _collect_post_sync_shared_batch(
                rollout,
                rollout_cfg,
                tokenizer,
                tag="pre",
                batch_size=args.post_sync_batch,
                server_mode=args.server_mode,
            )
            probe_results["probe_post_sync"] = {"pre_sync_prefix_cache": pre_pc}
            records_for_w0_oracle["probe_post_sync_pre"] = pre_sync_recs

        # Phase 2: Release rollout KV + weights once, then score ALL W0 rollout records with FP32 oracle.
        eff_min_drop_gb = (
            10.0
            if args.num_gpu_blocks_override is not None
            else float(cfg["rollout"].get("min_release_hbm_drop_gb", 30.0))
        )
        if not args.skip_fp32_oracle and records_for_w0_oracle:
            rel_diag = release_rollout_verified(rollout, actor_model, min_drop_gb=eff_min_drop_gb)
            for key, recs in records_for_w0_oracle.items():
                orc = score_records_with_fp32_oracle(
                    actor_model,
                    recs,
                    mesh=mesh,
                    bucket_len=args.oracle_bucket_len,
                    batch_size=args.oracle_batch_size,
                    chunk_size=args.oracle_chunk_size,
                    pad_id=pad_id,
                    min_ratio_in_band=DEFAULT_MIN_RATIO_IN_BAND,
                    max_train_infer_kl=DEFAULT_MAX_TRAIN_INFER_KL,
                )
                lps_by_id = orc["trainer_logprobs_by_id"]
                if key == "probe_post_sync_pre":
                    probe_results["probe_post_sync"]["pre_sync_fp32_oracle"] = {
                        "metrics": orc["metrics"],
                        "overflow_tokens": orc["overflow_tokens"],
                        "skipped_over_bucket": orc["skipped_over_bucket"],
                    }
                elif key == "probe_3628":
                    per_rec = {
                        r.probe_id: compute_parity_metrics(
                            [r],
                            [lps_by_id[r.probe_id]],
                            min_ratio_in_band=DEFAULT_MIN_RATIO_IN_BAND,
                            max_train_infer_kl=DEFAULT_MAX_TRAIN_INFER_KL,
                        )
                        for r in recs
                        if r.probe_id in lps_by_id
                    }
                    probe_results["probe_3628"]["semantic"] = evaluate_3628_outputs(
                        cases_3628, recs, per_record_parity=per_rec
                    )
                    probe_results["probe_3628"]["fp32_oracle"] = {
                        "metrics": orc["metrics"],
                        "overflow_tokens": orc["overflow_tokens"],
                        "skipped_over_bucket": orc["skipped_over_bucket"],
                    }
                elif key == "probe_4038":
                    post_sw_recs = [
                        r for r in recs if r.metadata.get("is_post_switch_window") and r.probe_id in lps_by_id
                    ]
                    steady_recs = [
                        r for r in recs if not r.metadata.get("is_post_switch_window") and r.probe_id in lps_by_id
                    ]
                    probe_results["probe_4038"]["fp32_oracle"] = {
                        "metrics": orc["metrics"],
                        "post_switch_window_metrics": (
                            compute_parity_metrics(post_sw_recs, [lps_by_id[r.probe_id] for r in post_sw_recs])
                            if post_sw_recs
                            else None
                        ),
                        "steady_state_metrics": (
                            compute_parity_metrics(steady_recs, [lps_by_id[r.probe_id] for r in steady_recs])
                            if steady_recs
                            else None
                        ),
                        "overflow_tokens": orc["overflow_tokens"],
                        "skipped_over_bucket": orc["skipped_over_bucket"],
                    }
                else:
                    probe_results[key]["fp32_oracle"] = {
                        "metrics": orc["metrics"],
                        "overflow_tokens": orc["overflow_tokens"],
                        "skipped_over_bucket": orc["skipped_over_bucket"],
                    }

            # Phase 3: Post-weight-sync invalidation check (perturb W0 -> W1, sync+restore, score vs FP32(W1)).
            if "post_sync" in probes and pre_sync_recs:
                delta = float(args.post_sync_delta)
                orig_state = nnx.state(actor_model, nnx.Param)
                cpu_dev = jax.devices("cpu")[0]
                saved_cpu = jax.tree_util.tree_map(
                    lambda x: jax.device_put(x, cpu_dev) if hasattr(x, "dtype") else x, orig_state
                )
                try:
                    with mesh:
                        perturbed = jax.tree_util.tree_map(
                            lambda x: x + jnp.asarray(delta, dtype=x.dtype) if hasattr(x, "dtype") else x,
                            orig_state,
                        )
                        nnx.update(actor_model, perturbed)
                    rollout.update_params(nnx.state(actor_model, nnx.Param))
                    rollout.restore_after_training()
                    post_pc, post_recs = _collect_post_sync_shared_batch(
                        rollout,
                        rollout_cfg,
                        tokenizer,
                        tag="post",
                        batch_size=args.post_sync_batch,
                        server_mode=args.server_mode,
                    )
                    shifts: list[float] = []
                    for pre_r, post_r in zip(pre_sync_recs, post_recs, strict=True):
                        n_cmp = min(len(pre_r.sampler_logprobs), len(post_r.sampler_logprobs))
                        if n_cmp > 0:
                            s = np.max(
                                np.abs(
                                    np.asarray(post_r.sampler_logprobs[:n_cmp], dtype=np.float64)
                                    - np.asarray(pre_r.sampler_logprobs[:n_cmp], dtype=np.float64)
                                )
                            )
                            shifts.append(float(s))
                    max_shift = max(shifts) if shifts else 0.0

                    release_rollout_verified(rollout, actor_model, min_drop_gb=eff_min_drop_gb)
                    post_orc = score_records_with_fp32_oracle(
                        actor_model,
                        post_recs,
                        mesh=mesh,
                        bucket_len=args.oracle_bucket_len,
                        batch_size=args.oracle_batch_size,
                        chunk_size=args.oracle_chunk_size,
                        pad_id=pad_id,
                    )
                    pre_m = probe_results["probe_post_sync"]["pre_sync_fp32_oracle"]["metrics"]
                    probe_results["probe_post_sync"]["post_sync_prefix_cache"] = post_pc
                    probe_results["probe_post_sync"]["invalidation"] = evaluate_post_sync_invalidation(
                        pre_m,
                        post_orc["metrics"],
                        max_abs_shift_vs_w0=max_shift,
                        perturbation_delta=delta,
                    )
                finally:
                    with mesh:
                        restored = jax.tree_util.tree_map(
                            lambda cur, saved: jax.device_put(saved, cur.sharding)
                            if hasattr(cur, "sharding") and hasattr(saved, "dtype")
                            else saved,
                            nnx.state(actor_model, nnx.Param),
                            saved_cpu,
                        )
                        nnx.update(actor_model, restored)
            probe_results["release_diag"] = rel_diag
        elif "3628" in probes:
            probe_results["probe_3628"]["semantic"] = evaluate_3628_outputs(
                cases_3628, records_for_w0_oracle.get("probe_3628", [])
            )

        return {
            "dry_run": False,
            "environment": {
                "model": cfg["model"]["hf_repo_id"],
                "maxtext_model_name": cfg["model"]["maxtext_model_name"],
                "maxtext_sha": stack["maxtext_sha"],
                "tpu_inference_sha": stack["tpu_inference_sha"],
                "vllm_sha": stack["vllm_sha"],
                "tokamax_version": stack["tokamax_version"],
                "layout": args.layout,
                "enable_prefix_caching": bool(args.enable_pc),
                "prefix_cache_retention_interval": eff_retention if args.enable_pc else None,
                "num_gpu_blocks_override": args.num_gpu_blocks_override,
                "max_model_len": args.max_model_len,
                "max_num_batched_tokens": args.max_num_batched_tokens,
                "block_size": eff_block_size,
                "server_mode": bool(args.server_mode),
            },
            "hbm_end": snapshot_hbm_gb(),
            "probes": probe_results,
        }
    finally:
        stop_rollout(rollout)


def _run_subprocess_matrix(args: argparse.Namespace) -> dict[str, Any]:
    """Run each `(enable_pc, retention_interval)` cell in a fresh child process for clean HBM."""
    intervals = [int(x.strip()) for x in args.compare_retention_intervals.split(",") if x.strip()]
    cells: list[tuple[str, bool, int | None]] = [(f"pc_on_ret_{iv}", True, iv) for iv in intervals]
    if args.include_pc_off:
        cells.append(("pc_off", False, None))

    runs: dict[str, Any] = {}
    markdown_sections: list[str] = []
    for label, enable_pc, ret_iv in cells:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
            tmp_out = Path(fh.name)
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--layout",
            args.layout,
            "--probes",
            args.probes,
            "--max-model-len",
            str(args.max_model_len),
            "--segments-4038",
            str(args.segments_4038),
            "--long-4038",
            str(args.long_4038),
            "--short-4038",
            str(args.short_4038),
            "--concurrency-4038",
            str(args.concurrency_4038),
            "--seed-len-3628",
            str(args.seed_len_3628),
            "--churn-count-3628",
            str(args.churn_count_3628),
            "--churn-len-3628",
            str(args.churn_len_3628),
            "--concurrency-4089",
            str(args.concurrency_4089),
            "--rounds-4089",
            str(args.rounds_4089),
            "--count-max-4089",
            str(args.count_max_4089),
            "--oracle-bucket-len",
            str(args.oracle_bucket_len),
            "--oracle-batch-size",
            str(args.oracle_batch_size),
            "--oracle-chunk-size",
            str(args.oracle_chunk_size),
            "--oracle-max-samples",
            str(args.oracle_max_samples),
            "--out",
            str(tmp_out),
            "--enable-pc" if enable_pc else "--no-enable-pc",
            "--server-mode" if args.server_mode else "--no-server-mode",
        ]
        if args.config is not None:
            cmd.extend(["--config", str(args.config)])
        if ret_iv is not None:
            cmd.extend(["--retention-interval", str(ret_iv)])
        if args.num_gpu_blocks_override is not None:
            cmd.extend(["--num-gpu-blocks-override", str(args.num_gpu_blocks_override)])
        if args.max_num_batched_tokens is not None:
            cmd.extend(["--max-num-batched-tokens", str(args.max_num_batched_tokens)])
        if args.block_size is not None:
            cmd.extend(["--block-size", str(args.block_size)])
        if args.hbm_util is not None:
            cmd.extend(["--hbm-util", str(args.hbm_util)])
        if args.skip_fp32_oracle:
            cmd.append("--skip-fp32-oracle")
        try:
            proc = subprocess.run(cmd, check=False, text=True, capture_output=True)
            if tmp_out.is_file() and tmp_out.stat().st_size > 0:
                cell_doc = json.loads(tmp_out.read_text(encoding="utf-8"))
                runs[label] = cell_doc
                markdown_sections.append(f"## Cell `{label}`\n\n{format_markdown_summary(cell_doc)}")
            else:
                runs[label] = {
                    "error": (proc.stderr or proc.stdout)[-800:],
                    "returncode": proc.returncode,
                }
        finally:
            tmp_out.unlink(missing_ok=True)

    return {"matrix_ablation": True, "runs": runs, "markdown_summary": "\n".join(markdown_sections)}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="TPU v6e-8 Hybrid GDN/Attention Prefix-Caching Stress & FP32 Oracle Parity Suite"
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--layout", default="layout_a", choices=["layout_a", "layout_a_serving", "layout_a0"])
    parser.add_argument(
        "--preset",
        choices=["quick-exp2", "production-32k"],
        default=None,
        help="Apply preset defaults: 'quick-exp2' sets max_model_len=8192, num_gpu_blocks_override=1024, "
        "max_num_batched_tokens=2048 to deterministically exercise KV pressure + chunk boundaries.",
    )
    parser.add_argument(
        "--probes",
        default="4038,3628,4089,post_sync",
        help="Comma-separated subset of: 4038,3628,4089,post_sync",
    )
    parser.add_argument("--enable-pc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--retention-interval", type=int, default=None)
    parser.add_argument(
        "--compare-retention-intervals",
        type=str,
        default=None,
        help="Comma-separated retention intervals to run in isolated child processes (e.g. '64,0').",
    )
    parser.add_argument(
        "--include-pc-off",
        action="store_true",
        help="When using --compare-retention-intervals, also run a clean PC=OFF control cell.",
    )
    parser.add_argument("--num-gpu-blocks-override", type=int, default=None)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--block-size", type=int, default=None)
    parser.add_argument("--hbm-util", type=float, default=None)
    parser.add_argument("--server-mode", action=argparse.BooleanOptionalAction, default=False)
    # Probe 4038 parameters
    parser.add_argument("--segments-4038", type=int, default=6)
    parser.add_argument("--long-4038", type=int, default=64)
    parser.add_argument("--short-4038", type=int, default=16)
    parser.add_argument("--concurrency-4038", type=int, default=64)
    # Probe 3628 parameters
    parser.add_argument("--seed-len-3628", type=int, default=4096)
    parser.add_argument("--churn-count-3628", type=int, default=160)
    parser.add_argument("--churn-len-3628", type=int, default=1024)
    # Probe 4089 parameters
    parser.add_argument("--concurrency-4089", type=int, default=4)
    parser.add_argument("--rounds-4089", type=int, default=3)
    parser.add_argument("--count-max-4089", type=int, default=200)
    parser.add_argument("--stagger-4089-s", type=float, default=0.4)
    # Probe post_sync parameters
    parser.add_argument("--post-sync-batch", type=int, default=8)
    parser.add_argument("--post-sync-delta", type=float, default=5e-3)
    # FP32 oracle parameters
    parser.add_argument("--skip-fp32-oracle", action="store_true")
    parser.add_argument("--oracle-bucket-len", type=int, default=8192)
    parser.add_argument("--oracle-batch-size", type=int, default=2)
    parser.add_argument("--oracle-chunk-size", type=int, default=512)
    parser.add_argument("--oracle-max-samples", type=int, default=32)
    # Output & dry-run
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.preset == "quick-exp2":
        if args.num_gpu_blocks_override is None:
            args.num_gpu_blocks_override = 1024
        args.max_model_len = 8192
        args.max_num_batched_tokens = 2048
    elif args.preset == "production-32k":
        args.max_model_len = 32768
        args.num_gpu_blocks_override = None

    probes = [p.strip() for p in args.probes.split(",") if p.strip()]
    unknown = [p for p in probes if p not in ALL_PROBES]
    if unknown:
        raise ValueError(f"Unknown probe(s): {unknown}. Allowed: {ALL_PROBES}")

    if args.dry_run:
        report = _run_dry_run(probes)
        md = format_markdown_summary(report)
    elif args.compare_retention_intervals:
        report = _run_subprocess_matrix(args)
        md = str(report.get("markdown_summary", ""))
    else:
        cfg = load_config(args.config)
        report = _run_live_single_boot(args, cfg, probes)
        md = format_markdown_summary(report)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
