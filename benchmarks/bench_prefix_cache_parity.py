"""TPU v6e-8 benchmark: Hybrid Mamba/GDN prefix caching, decode scaling, per-token parity, and flush check.

Usage (inside the TPU container):
  python benchmarks/bench_prefix_cache_parity.py --config configs/v6e_qwen35_9b.yaml --layout layout_a --mode stress
  python benchmarks/bench_prefix_cache_parity.py --config configs/v6e_qwen35_9b.yaml --layout layout_a --mode parity
  python benchmarks/bench_prefix_cache_parity.py --config configs/v6e_qwen35_9b.yaml --layout layout_a --mode flush
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from qwen35_tpu_rl.config import load_config
from qwen35_tpu_rl.maxtext_sharding import (
    boot_maxtext_vllm_rollout,
    configure_jax_xla_cache,
    read_prefix_cache_metrics,
    snapshot_hbm_gb,
    stop_rollout,
)


def _make_token_ids(tokenizer: Any, seed_text: str, target_len: int) -> list[int]:
    ids = tokenizer.encode(seed_text, add_special_tokens=False)
    reps = (target_len // max(1, len(ids))) + 2
    return (ids * reps)[:target_len]


def _bench_decode_batch(
    rollout: Any, rollout_cfg: Any, tokenizer: Any, batch_size: int, max_tokens: int
) -> dict[str, Any]:
    warm_prompts = [
        _make_token_ids(tokenizer, f"Warmup item {i}: verify numerical logs. ", 512) for i in range(batch_size)
    ]
    timed_prompts = [
        _make_token_ids(tokenizer, f"Timed item {i}: analyze trace output. ", 512) for i in range(batch_size)
    ]
    cfg = dataclasses.replace(rollout_cfg, max_tokens_to_generate=max_tokens, temperature=0.7, return_logprobs=True)
    rollout.generate(None, rollout_config=cfg, prompt_token_ids=warm_prompts)
    t0 = time.perf_counter()
    out = rollout.generate(None, rollout_config=cfg, prompt_token_ids=timed_prompts)
    wall = time.perf_counter() - t0
    lens = [len(t) for t in out.tokens]
    total_tok = sum(lens)
    has_nan = any(not bool(np.all(np.isfinite(np.asarray(lp, dtype=np.float64)))) for lp in (out.logprobs or []))
    return {
        "batch_size": batch_size,
        "wall_s": round(wall, 3),
        "mean_output_tokens": round(float(np.mean(lens)), 1),
        "tok_per_s": round(total_tok / max(wall, 1e-6), 2),
        "tok_per_s_per_seq": round((total_tok / max(wall, 1e-6)) / batch_size, 2),
        "has_nan": has_nan,
    }


def _bench_multiturn_stress(
    rollout: Any,
    rollout_cfg: Any,
    tokenizer: Any,
    *,
    batch_size: int = 32,
    n_turns: int = 20,
    init_prompt_toks: int = 2000,
    obs_toks_per_turn: int = 1250,
    max_out_toks: int = 256,
) -> dict[str, Any]:
    prompts = [
        _make_token_ids(tokenizer, f"Episode {i} initial context block. ", init_prompt_toks) for i in range(batch_size)
    ]
    obs_chunk = _make_token_ids(tokenizer, "Tool execution stdout observation record. ", obs_toks_per_turn)
    cfg = dataclasses.replace(rollout_cfg, max_tokens_to_generate=max_out_toks, temperature=0.7, return_logprobs=True)

    pc_before = read_prefix_cache_metrics(rollout)
    turn_timings: list[dict[str, Any]] = []
    for turn in range(n_turns):
        t0 = time.perf_counter()
        out = rollout.generate(None, rollout_config=cfg, prompt_token_ids=prompts)
        wall = time.perf_counter() - t0
        out_lens = [len(t) for t in out.tokens]
        turn_timings.append(
            {
                "turn": turn,
                "mean_prompt_tokens": round(float(np.mean([len(p) for p in prompts])), 1),
                "mean_output_tokens": round(float(np.mean(out_lens)), 1),
                "wall_s": round(wall, 3),
            }
        )
        prompts = [p + list(toks) + obs_chunk for p, toks in zip(prompts, out.tokens, strict=True)]

    pc_after = read_prefix_cache_metrics(rollout)
    q_delta = pc_after.get("vllm:prefix_cache_queries", 0.0) - pc_before.get("vllm:prefix_cache_queries", 0.0)
    h_delta = pc_after.get("vllm:prefix_cache_hits", 0.0) - pc_before.get("vllm:prefix_cache_hits", 0.0)
    return {
        "batch_size": batch_size,
        "n_turns": n_turns,
        "prefix_cache_queries_delta": q_delta,
        "prefix_cache_hits_delta": h_delta,
        "prefix_cache_hit_rate": round(h_delta / q_delta, 4) if q_delta > 0 else 0.0,
        "turn_timings": turn_timings,
        "hbm": snapshot_hbm_gb(),
    }


def _collect_greedy_turns(rollout: Any, rollout_cfg: Any, tokenizer: Any, n_turns: int = 3) -> list[dict[str, Any]]:
    cfg = dataclasses.replace(rollout_cfg, max_tokens_to_generate=64, temperature=0.0, top_p=1.0, return_logprobs=True)
    prompt = _make_token_ids(tokenizer, "Summarize audit finding carefully. ", 2100)
    obs = _make_token_ids(tokenizer, "Next file inspection output: checksum verified. ", 3350)
    turns: list[dict[str, Any]] = []
    for t in range(n_turns):
        out = rollout.generate(None, rollout_config=cfg, prompt_token_ids=[prompt])
        toks = [int(x) for x in out.tokens[0]]
        lps = [float(x) for x in out.logprobs[0]]
        turns.append(
            {
                "turn": t,
                "prompt_len": len(prompt),
                "prompt_len_mod_64": len(prompt) % 64,
                "tokens": toks,
                "logprobs": lps,
            }
        )
        prompt = prompt + toks + obs
    return turns


def _probe_weight_sensitivity(rollout: Any, actor_model: Any, rollout_cfg: Any, tokenizer: Any) -> dict[str, Any]:
    """Perturb actor weights, call `update_params`, and measure logprob shift on the same cached prompt.

    Note: A nonzero shift establishes sensitivity to the weight update; certifying full cache invalidation
    additionally requires comparing post-sync logprobs against a freshly booted engine at the same weights.
    """
    import jax
    import jax.numpy as jnp
    from flax import nnx

    cfg = dataclasses.replace(rollout_cfg, max_tokens_to_generate=16, temperature=0.0, top_p=1.0, return_logprobs=True)
    prompt = _make_token_ids(tokenizer, "Verify prefix cache sensitivity after policy weight sync. ", 512)
    out_before = rollout.generate(None, rollout_config=cfg, prompt_token_ids=[prompt])
    lp_before = np.asarray(out_before.logprobs[0], dtype=np.float32)

    params = nnx.state(actor_model, nnx.Param)
    perturbed = jax.tree_util.tree_map(
        lambda x: x + jnp.asarray(5e-3, dtype=x.dtype) if hasattr(x, "dtype") else x,
        params,
    )
    rollout.update_params(perturbed)
    out_after = rollout.generate(None, rollout_config=cfg, prompt_token_ids=[prompt])
    lp_after = np.asarray(out_after.logprobs[0], dtype=np.float32)
    n_cmp = min(len(lp_before), len(lp_after))
    max_shift = float(np.max(np.abs(lp_after[:n_cmp] - lp_before[:n_cmp])))
    return {
        "compared_tokens": n_cmp,
        "perturbation_delta": 5e-3,
        "max_abs_lp_shift": round(max_shift, 6),
        "weight_sensitivity_observed": max_shift > 1e-4,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TPU v6e-8 Hybrid Mamba/GDN prefix caching & parity benchmark")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--layout", default="layout_a", choices=["layout_a", "layout_a_serving", "layout_a0"])
    parser.add_argument("--mode", default="stress", choices=["stress", "parity", "flush"])
    parser.add_argument("--batch-sizes", default="64", help="Comma-separated decode batch sizes (e.g. 64,96,128)")
    parser.add_argument("--hbm-util", type=float, default=None)
    parser.add_argument("--enable-pc", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_jax_xla_cache(cfg)
    hf_dir = Path(cfg["paths"]["hf_model_dir"])
    orbax_items = str(cfg["paths"]["orbax_items_path"])

    if args.mode == "stress":
        rollout, _, _, tokenizer, rcfg, _ = boot_maxtext_vllm_rollout(
            cfg,
            hf_dir,
            orbax_items,
            layout_name=args.layout,
            enable_prefix_caching=args.enable_pc,
            hbm_utilization=args.hbm_util,
            trainer_weight_dtype="bfloat16",
            create_optimizer_first=False,
        )
        try:
            batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
            decode_sweep = {f"b{b}": _bench_decode_batch(rollout, rcfg, tokenizer, b, 256) for b in batch_sizes}
            result = {
                "layout": args.layout,
                "enable_prefix_caching": args.enable_pc,
                "decode_sweep": decode_sweep,
                "multiturn_stress": _bench_multiturn_stress(rollout, rcfg, tokenizer),
            }
        finally:
            stop_rollout(rollout)
    elif args.mode == "flush":
        rollout, actor, _, tokenizer, rcfg, _ = boot_maxtext_vllm_rollout(
            cfg,
            hf_dir,
            orbax_items,
            layout_name=args.layout,
            enable_prefix_caching=True,
            hbm_utilization=args.hbm_util or 0.80,
            trainer_weight_dtype="bfloat16",
            create_optimizer_first=False,
        )
        try:
            result = {
                "layout": args.layout,
                "weight_sensitivity": _probe_weight_sensitivity(rollout, actor, rcfg, tokenizer),
            }
        finally:
            stop_rollout(rollout)
    else:
        # Compare PC=ON vs PC=OFF across 3 greedy turns (2.1k -> 5.5k -> 8.9k).
        on_rollout, _, _, tok, rcfg_on, _ = boot_maxtext_vllm_rollout(
            cfg,
            hf_dir,
            orbax_items,
            layout_name=args.layout,
            enable_prefix_caching=True,
            hbm_utilization=0.80,
            trainer_weight_dtype="bfloat16",
            create_optimizer_first=False,
        )
        try:
            on_turns = _collect_greedy_turns(on_rollout, rcfg_on, tok)
        finally:
            stop_rollout(on_rollout)

        off_rollout, _, _, tok2, rcfg_off, _ = boot_maxtext_vllm_rollout(
            cfg,
            hf_dir,
            orbax_items,
            layout_name=args.layout,
            enable_prefix_caching=False,
            hbm_utilization=0.80,
            trainer_weight_dtype="bfloat16",
            create_optimizer_first=False,
        )
        try:
            off_turns = _collect_greedy_turns(off_rollout, rcfg_off, tok2)
        finally:
            stop_rollout(off_rollout)

        diffs: list[dict[str, Any]] = []
        for a, b in zip(on_turns, off_turns, strict=True):
            n = min(len(a["tokens"]), len(b["tokens"]))
            mismatches = [i for i in range(n) if a["tokens"][i] != b["tokens"][i]]
            exact = n - len(mismatches)
            abs_d = np.abs(np.asarray(a["logprobs"][:n]) - np.asarray(b["logprobs"][:n]))
            diffs.append(
                {
                    "turn": a["turn"],
                    "prompt_len": a["prompt_len"],
                    "prompt_len_mod_64": a["prompt_len_mod_64"],
                    "exact_match": f"{exact}/{n}",
                    "first_mismatch_pos": mismatches[0] if mismatches else None,
                    "med_abs_lp_diff": round(float(np.median(abs_d)), 6),
                    "p99_abs_lp_diff": round(float(np.percentile(abs_d, 99)), 6),
                    "max_abs_lp_diff": round(float(np.max(abs_d)), 6),
                }
            )
        result = {"layout": args.layout, "pc_on_vs_off_turns": diffs}

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
