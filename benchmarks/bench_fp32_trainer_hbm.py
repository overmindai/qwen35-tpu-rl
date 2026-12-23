"""TPU v6e-8 benchmark: Full-weight FP32 projection policy sweep, masked lm_head check, and GDN packing controls.

Usage (inside the TPU container):
  python benchmarks/bench_fp32_trainer_hbm.py --mode parity-32k --full-chunk-size 1024 --masked-chunk-size 1024
  python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 16384 --batch-size 2 --qkv-remat device
  python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 --qkv-remat remat
  python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 \
    --attn-proj-remat device --qkv-remat remat
  python benchmarks/bench_fp32_trainer_hbm.py --mode gdn-packing --control substitute-a \
    --seg-a-len 6101 --seg-b-len 6144
  python benchmarks/bench_fp32_trainer_hbm.py --mode gdn-packing --control offset \
    --seg-a-len 6101 --seg-b-len 6144 --align-to 64
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from qwen35_tpu_rl.config import load_config
from qwen35_tpu_rl.masked_lm_head import (
    build_packed_batch,
    chunked_fp32_sequence_logprobs,
    masked_fp32_sequence_logprobs,
    preshard_optimizer_on_mesh,
)
from qwen35_tpu_rl.maxtext_sharding import (
    assert_fp32_trainer_and_opt,
    build_maxtext_rl_config,
    configure_jax_xla_cache,
    snapshot_hbm_gb,
)


def _synthetic_sparse_batch(
    bsz: int,
    seq_len: int,
    *,
    active_frac: float = 0.15,
    seed: int = 42,
    mask_pattern: str = "multi-span",
) -> tuple[jax.Array, jax.Array]:
    """Create a synthetic batch matching the 8-span ~15% active mask used in the original v6e-8 sweep."""
    rng = np.random.default_rng(seed)
    toks = rng.integers(100, 30000, size=(bsz, seq_len), dtype=np.int32)
    mask = np.zeros((bsz, seq_len - 1), dtype=np.float32)
    target_active = int((seq_len - 1) * active_frac)
    if mask_pattern == "suffix":
        mask[:, -target_active:] = 1.0
    else:
        n_turns = 8
        per_turn = max(16, target_active // n_turns)
        stride = (seq_len - 1) // n_turns
        for t in range(n_turns):
            start = min(seq_len - 1 - per_turn, t * stride + max(1, stride - per_turn))
            mask[:, start : start + per_turn] = 1.0
    return jnp.asarray(toks), jnp.asarray(mask)


def _bucket_policy(cfg: dict[str, Any], seq_len: int) -> tuple[int, int]:
    policies = cfg.get("precision_and_sharding", {}).get("trainer_bucket_policies", {})
    pol = policies.get(seq_len) or policies.get(str(seq_len))
    if isinstance(pol, dict):
        return int(pol["max_active_per_row"]), int(pol.get("lm_head_chunk_size", 1024))
    chunk = 1024
    return ((int(seq_len * 0.16) + chunk - 1) // chunk) * chunk, chunk


def run_masked_parity_32k(
    cfg: dict[str, Any],
    *,
    full_chunk_size: int = 1024,
    masked_chunk_size: int = 1024,
    gdn_in_proj_kernel_order: bool = False,
) -> dict[str, Any]:
    """Compare masked vs. full FP32 lm_head without stacking duplicate gradient trees in TPU HBM."""
    from flax import nnx
    from maxtext.utils import model_creation_utils

    mcfg = build_maxtext_rl_config(
        cfg,
        str(cfg["paths"]["orbax_items_path"]),
        max_target_length=32768,
        per_device_batch_size=1,
        qkv_proj_remat="remat",
        gdn_in_proj_kernel_order=gdn_in_proj_kernel_order,
    )
    model, mesh = model_creation_utils.from_pretrained(mcfg, wrap_with_tunix_adapter=True, tokenizer_pad_id=0)
    toks, mask = _synthetic_sparse_batch(2, 32768, active_frac=0.15, seed=42, mask_pattern="multi-span")
    max_active, _ = _bucket_policy(cfg, 32768)

    # Timed functions return only scalars + logprobs so XLA can free per-layer gradient buffers immediately.
    @nnx.jit
    def full_timed(m: Any, x: jax.Array, msk: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        def loss_fn(mod: Any) -> tuple[jax.Array, jax.Array]:
            lp = chunked_fp32_sequence_logprobs(mod, x, chunk_size=full_chunk_size)
            loss = -jnp.sum(jnp.where(msk > 0.0, lp, 0.0)) / jnp.maximum(jnp.sum(msk), 1.0)
            return loss, lp

        (loss, lp), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        return loss, optax.global_norm(grads), lp

    @nnx.jit
    def masked_timed(m: Any, x: jax.Array, msk: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        def loss_fn(mod: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            lp, ovf = masked_fp32_sequence_logprobs(
                mod, x, msk, max_active_per_row=max_active, chunk_size=masked_chunk_size
            )
            loss = -jnp.sum(jnp.where(msk > 0.0, lp, 0.0)) / jnp.maximum(jnp.sum(msk), 1.0)
            return loss, (lp, ovf)

        (loss, (lp, ovf)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        return loss, optax.global_norm(grads), lp, ovf

    # Untimed per-leaf gradient checks offload grads_full to host RAM before running masked_grads.
    @nnx.jit
    def full_grads_only(m: Any, x: jax.Array, msk: jax.Array) -> Any:
        def loss_fn(mod: Any) -> jax.Array:
            lp = chunked_fp32_sequence_logprobs(mod, x, chunk_size=full_chunk_size)
            return -jnp.sum(jnp.where(msk > 0.0, lp, 0.0)) / jnp.maximum(jnp.sum(msk), 1.0)

        return nnx.grad(loss_fn)(m)

    @nnx.jit
    def masked_grads_only(m: Any, x: jax.Array, msk: jax.Array) -> Any:
        def loss_fn(mod: Any) -> jax.Array:
            lp, _ = masked_fp32_sequence_logprobs(
                mod, x, msk, max_active_per_row=max_active, chunk_size=masked_chunk_size
            )
            return -jnp.sum(jnp.where(msk > 0.0, lp, 0.0)) / jnp.maximum(jnp.sum(msk), 1.0)

        return nnx.grad(loss_fn)(m)

    with mesh:
        l_full, g_full, lp_full = full_timed(model, toks, mask)
        jax.block_until_ready((l_full, g_full, lp_full))
        t0 = time.perf_counter()
        l_full, g_full, lp_full = full_timed(model, toks, mask)
        jax.block_until_ready((l_full, g_full, lp_full))
        full_s = time.perf_counter() - t0
        lp_full_host = np.asarray(jax.device_get(lp_full), dtype=np.float64)
        del lp_full

        l_mask, g_mask, lp_mask, ovf = masked_timed(model, toks, mask)
        jax.block_until_ready((l_mask, g_mask, lp_mask, ovf))
        t1 = time.perf_counter()
        l_mask, g_mask, lp_mask, ovf = masked_timed(model, toks, mask)
        jax.block_until_ready((l_mask, g_mask, lp_mask, ovf))
        masked_s = time.perf_counter() - t1
        lp_mask_host = np.asarray(jax.device_get(lp_mask), dtype=np.float64)
        del lp_mask

        grads_full_dev = full_grads_only(model, toks, mask)
        jax.block_until_ready(grads_full_dev)
        grads_full_host = [
            np.asarray(x, dtype=np.float32) for x in jax.device_get(jax.tree_util.tree_leaves(grads_full_dev))
        ]
        del grads_full_dev

        grads_mask_dev = masked_grads_only(model, toks, mask)
        jax.block_until_ready(grads_mask_dev)
        grads_mask_host = [
            np.asarray(x, dtype=np.float32) for x in jax.device_get(jax.tree_util.tree_leaves(grads_mask_dev))
        ]
        del grads_mask_dev

    leaf_rel_l2 = [
        float(np.linalg.norm(gf - gm) / max(float(np.linalg.norm(gf)), 1e-8))
        for gf, gm in zip(grads_full_host, grads_mask_host, strict=True)
    ]
    active = np.asarray(mask) > 0.0
    lp_diff = np.abs(lp_full_host[active] - lp_mask_host[active])
    loss_diff = abs(float(l_full) - float(l_mask))
    gnorm_rel = abs(float(g_full) - float(g_mask)) / max(abs(float(g_full)), 1e-8)
    max_lp_diff = float(np.max(lp_diff))
    return {
        "seq_len": 32768,
        "batch_size": 2,
        "active_tokens_per_row": int(np.max(np.sum(active, axis=-1))),
        "max_active_per_row": max_active,
        "full_chunk_size": full_chunk_size,
        "masked_chunk_size": masked_chunk_size,
        "gdn_in_proj_kernel_order": gdn_in_proj_kernel_order,
        "overflow_tokens": int(ovf),
        "loss_abs_diff": round(loss_diff, 8),
        "grad_norm_rel_diff": round(gnorm_rel, 8),
        "max_leaf_grad_rel_l2": round(max(leaf_rel_l2) if leaf_rel_l2 else 0.0, 8),
        "max_abs_lp_diff": round(max_lp_diff, 8),
        "strict_thresholds_passed": bool(
            int(ovf) == 0 and loss_diff < 1e-5 and gnorm_rel < 1e-4 and max_lp_diff < 1e-4
        ),
        "full_warm_s": round(full_s, 3),
        "masked_warm_s": round(masked_s, 3),
        "speedup_x": round(full_s / max(masked_s, 1e-6), 3),
    }


def run_trainer_step_bench(
    cfg: dict[str, Any],
    *,
    seq_len: int,
    batch_size: int,
    qkv_remat: str,
    attn_proj_remat: str | None = None,
    mask_pattern: str = "multi-span",
) -> dict[str, Any]:
    from flax import nnx
    from maxtext.utils import model_creation_utils

    if batch_size < 2 or batch_size % 2 != 0:
        raise ValueError(f"batch_size must be an even integer >= 2 for ici_fsdp_parallelism=2, got {batch_size}")
    per_dev = batch_size // 2
    eff_attn_remat = qkv_remat if attn_proj_remat is None else attn_proj_remat
    mcfg = build_maxtext_rl_config(
        cfg,
        str(cfg["paths"]["orbax_items_path"]),
        max_target_length=seq_len,
        per_device_batch_size=per_dev,
        qkv_proj_remat=qkv_remat,
        attn_proj_remat=eff_attn_remat,
        gdn_in_proj_kernel_order=True,
    )
    model, mesh = model_creation_utils.from_pretrained(mcfg, wrap_with_tunix_adapter=True, tokenizer_pad_id=0)
    with mesh:
        optimizer = nnx.Optimizer(model, optax.adamw(learning_rate=1e-6), wrt=nnx.Param)
        preshard_info = preshard_optimizer_on_mesh(optimizer, mesh)
    fp32 = assert_fp32_trainer_and_opt(model, optimizer)
    toks, mask = _synthetic_sparse_batch(batch_size, seq_len, active_frac=0.15, seed=42, mask_pattern=mask_pattern)
    max_active, chunk_size = _bucket_policy(cfg, seq_len)

    trace_counter = [0]

    @nnx.jit(donate_argnums=(0, 1))
    def train_step(m: Any, opt: Any, x: jax.Array, msk: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        trace_counter[0] += 1

        def loss_fn(mod: Any) -> tuple[jax.Array, jax.Array]:
            lp, ovf = masked_fp32_sequence_logprobs(
                mod, x, msk, max_active_per_row=max_active, chunk_size=chunk_size
            )
            loss = -jnp.sum(jnp.where(msk > 0.0, lp, 0.0)) / jnp.maximum(jnp.sum(msk), 1.0)
            return loss, ovf

        (loss, ovf), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        gnorm = optax.global_norm(grads)
        opt.update(m, grads)
        return loss, gnorm, ovf

    walls: list[float] = []
    traces: list[int] = []
    with mesh:
        for _ in range(3):
            before_tr = trace_counter[0]
            t0 = time.perf_counter()
            loss, gnorm, ovf = train_step(model, optimizer, toks, mask)
            jax.block_until_ready((loss, gnorm, ovf))
            if int(ovf) != 0:
                raise RuntimeError(f"masked_fp32_sequence_logprobs overflowed by {int(ovf)} active tokens")
            walls.append(round(time.perf_counter() - t0, 3))
            traces.append(trace_counter[0] - before_tr)

    warm_min_s = min(walls[1:]) if len(walls) > 1 else walls[0]
    warm_last_s = walls[-1]
    return {
        "seq_len": seq_len,
        "batch_size": batch_size,
        "active_tokens_per_row": int(jnp.max(jnp.sum(mask > 0.0, axis=-1))),
        "max_active_per_row": max_active,
        "chunk_size": chunk_size,
        "mask_pattern": mask_pattern,
        "attn_proj_remat": eff_attn_remat,
        "qkv_proj_remat": qkv_remat,
        "preshard_info": preshard_info,
        "fp32_contract": fp32,
        "step_walls_s": walls,
        "traces_per_step": traces,
        "warm_step_min_s": warm_min_s,
        "warm_step_last_s": warm_last_s,
        "warm_tok_per_s": round((batch_size * seq_len) / max(warm_min_s, 1e-6), 2),
        "hbm": snapshot_hbm_gb(),
    }


def run_gdn_packing_parity(
    cfg: dict[str, Any],
    *,
    seg_a_len: int,
    seg_b_len: int,
    align_to: int,
    control: str = "substitute-a",
    use_tokamax_gdn: bool | None = None,
) -> dict[str, Any]:
    """Run GDN document-independence diagnostics (`substitute-a` fixed-offset control or `offset` comparison)."""
    from flax import nnx
    from maxtext.utils import model_creation_utils

    bucket = 16384
    mcfg = build_maxtext_rl_config(
        cfg,
        str(cfg["paths"]["orbax_items_path"]),
        max_target_length=bucket,
        per_device_batch_size=1,
        qkv_proj_remat="remat",
        use_tokamax_gdn=use_tokamax_gdn,
        packing=True,
    )
    model, mesh = model_creation_utils.from_pretrained(mcfg, wrap_with_tunix_adapter=True, tokenizer_pad_id=0)
    rng = np.random.default_rng(2026)
    seq_a = rng.integers(100, 30000, size=(seg_a_len,), dtype=np.int32).tolist()
    seq_b = rng.integers(100, 30000, size=(seg_b_len,), dtype=np.int32).tolist()
    seq_c = rng.integers(100, 30000, size=(seg_b_len,), dtype=np.int32).tolist()
    seq_a_prime = rng.integers(100, 30000, size=(seg_a_len,), dtype=np.int32).tolist()

    @nnx.jit
    def score_batch(m: Any, tok: jax.Array, pos: jax.Array, seg: jax.Array) -> jax.Array:
        return chunked_fp32_sequence_logprobs(
            m, tok, positions=pos, decoder_segment_ids=seg, chunk_size=1024
        )

    def _run(batch: dict[str, np.ndarray]) -> np.ndarray:
        with mesh:
            lp = score_batch(
                model,
                jnp.asarray(batch["token_ids"]),
                jnp.asarray(batch["positions"]),
                jnp.asarray(batch["decoder_segment_ids"]),
            )
            jax.block_until_ready(lp)
        return np.asarray(lp[0], dtype=np.float64)

    # Keep companion FSDP row 1 fixed as `[seq_c]` across every condition so row 1 never confounds row 0.
    packed_ab = build_packed_batch([[seq_a, seq_b], [seq_c]], bucket_len=bucket, align_to=align_to)
    seg_b_start = int(np.argmax(packed_ab["decoder_segment_ids"][0] == 2))
    lp_ab_1 = _run(packed_ab)
    lp_b_1 = lp_ab_1[seg_b_start : seg_b_start + seg_b_len - 1]
    eff_tokamax = bool(cfg["model"]["use_tokamax_gdn"]) if use_tokamax_gdn is None else use_tokamax_gdn

    if control == "substitute-a":
        # Fixed-offset content-substitution control: repeat A+B for noise floor, then swap A -> A' keeping B fixed.
        lp_ab_2 = _run(packed_ab)
        packed_apb = build_packed_batch([[seq_a_prime, seq_b], [seq_c]], bucket_len=bucket, align_to=align_to)
        lp_apb = _run(packed_apb)
        lp_b_2 = lp_ab_2[seg_b_start : seg_b_start + seg_b_len - 1]
        lp_b_prime = lp_apb[seg_b_start : seg_b_start + seg_b_len - 1]
        repeat_diff = np.abs(lp_b_2 - lp_b_1)
        sub_diff = np.abs(lp_b_prime - lp_b_1)
        return {
            "control": "substitute-a",
            "use_tokamax_gdn": eff_tokamax,
            "bucket_len": bucket,
            "seg_a_len": seg_a_len,
            "seg_b_len": seg_b_len,
            "align_to": align_to,
            "seg_b_start": seg_b_start,
            "seg_b_start_mod_64": seg_b_start % 64,
            "repeat_noise_max_diff": round(float(np.max(repeat_diff)), 8),
            "substitute_a_med_diff": round(float(np.median(sub_diff)), 6),
            "substitute_a_p99_diff": round(float(np.percentile(sub_diff, 99)), 6),
            "substitute_a_first16_max_diff": round(float(np.max(sub_diff[:16])), 6),
            "substitute_a_max_diff": round(float(np.max(sub_diff)), 6),
        }

    unp_a = build_packed_batch([[seq_a], [seq_c]], bucket_len=bucket)
    unp_b = build_packed_batch([[seq_b], [seq_c]], bucket_len=bucket)
    lp_a = _run(unp_a)[: seg_a_len - 1]
    lp_b = _run(unp_b)[: seg_b_len - 1]
    diff_a = np.abs(lp_ab_1[: seg_a_len - 1] - lp_a)
    diff_b = np.abs(lp_b_1 - lp_b)
    return {
        "control": "offset",
        "use_tokamax_gdn": eff_tokamax,
        "bucket_len": bucket,
        "seg_a_len": seg_a_len,
        "seg_b_len": seg_b_len,
        "align_to": align_to,
        "seg_b_start": seg_b_start,
        "seg_b_start_mod_64": seg_b_start % 64,
        "seg_a_max_diff": round(float(np.max(diff_a)), 6),
        "seg_b_med_diff": round(float(np.median(diff_b)), 6),
        "seg_b_p99_diff": round(float(np.percentile(diff_b, 99)), 6),
        "seg_b_first16_max_diff": round(float(np.max(diff_b[:16])), 6),
        "seg_b_max_diff": round(float(np.max(diff_b)), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TPU v6e-8 full-weight FP32 trainer HBM & parity benchmark")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--mode", default="train", choices=["parity-32k", "train", "gdn-packing"])
    parser.add_argument("--seq-len", type=int, default=32768)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--qkv-remat", default="remat", choices=["remat", "device"])
    parser.add_argument("--attn-proj-remat", default=None, choices=["remat", "device"])
    parser.add_argument("--mask-pattern", default="multi-span", choices=["multi-span", "suffix"])
    parser.add_argument("--full-chunk-size", type=int, default=1024)
    parser.add_argument("--masked-chunk-size", type=int, default=1024)
    parser.add_argument("--gdn-in-proj-kernel-order", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--use-tokamax-gdn", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--seg-a-len", type=int, default=6101)
    parser.add_argument("--seg-b-len", type=int, default=6144)
    parser.add_argument("--align-to", type=int, default=1)
    parser.add_argument("--control", default="substitute-a", choices=["substitute-a", "offset"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_jax_xla_cache(cfg)

    if args.mode == "parity-32k":
        out = run_masked_parity_32k(
            cfg,
            full_chunk_size=args.full_chunk_size,
            masked_chunk_size=args.masked_chunk_size,
            gdn_in_proj_kernel_order=bool(args.gdn_in_proj_kernel_order),
        )
    elif args.mode == "gdn-packing":
        out = run_gdn_packing_parity(
            cfg,
            seg_a_len=args.seg_a_len,
            seg_b_len=args.seg_b_len,
            align_to=args.align_to,
            control=args.control,
            use_tokamax_gdn=args.use_tokamax_gdn,
        )
    else:
        out = run_trainer_step_bench(
            cfg,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            qkv_remat=args.qkv_remat,
            attn_proj_remat=args.attn_proj_remat,
            mask_pattern=args.mask_pattern,
        )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
