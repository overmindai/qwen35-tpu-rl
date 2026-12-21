"""TPU v6e-8 benchmark: Full-weight FP32 16k/32k HBM law, masked lm_head parity, and GDN packing check.

Usage (inside the TPU container):
  python benchmarks/bench_fp32_trainer_hbm.py --mode parity-32k
  python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 16384 --batch-size 2 --qkv-remat device
  python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 --qkv-remat remat
  python benchmarks/bench_fp32_trainer_hbm.py --mode gdn-packing --align-to 64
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


def _synthetic_sparse_batch(bsz: int, seq_len: int, active_frac: float = 0.15) -> tuple[jax.Array, jax.Array]:
    rng = np.random.default_rng(7)
    toks = rng.integers(100, 50000, size=(bsz, seq_len), dtype=np.int32)
    mask = np.zeros((bsz, seq_len - 1), dtype=np.float32)
    n_active = int((seq_len - 1) * active_frac)
    mask[:, -n_active:] = 1.0
    return jnp.asarray(toks), jnp.asarray(mask)


def run_masked_parity_32k(cfg: dict[str, Any]) -> dict[str, Any]:
    from flax import nnx
    from maxtext.utils import model_creation_utils

    mcfg = build_maxtext_rl_config(
        cfg,
        str(cfg["paths"]["orbax_items_path"]),
        max_target_length=32768,
        per_device_batch_size=1,
        qkv_proj_remat="remat",
        gdn_in_proj_kernel_order=False,
    )
    model, mesh = model_creation_utils.from_pretrained(mcfg, wrap_with_tunix_adapter=True, tokenizer_pad_id=0)
    toks, mask = _synthetic_sparse_batch(2, 32768, active_frac=0.15)

    @nnx.jit
    def full_step(m: Any, x: jax.Array, msk: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        def loss_fn(mod: Any) -> tuple[jax.Array, jax.Array]:
            lp = chunked_fp32_sequence_logprobs(mod, x, chunk_size=4096)
            loss = -jnp.sum(lp * msk) / jnp.maximum(jnp.sum(msk), 1.0)
            return loss, lp

        (loss, lp), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        return loss, optax.global_norm(grads), lp

    @nnx.jit
    def masked_step(m: Any, x: jax.Array, msk: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        def loss_fn(mod: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            lp, ovf = masked_fp32_sequence_logprobs(mod, x, msk, max_active_per_row=5120, chunk_size=1024)
            loss = -jnp.sum(lp * msk) / jnp.maximum(jnp.sum(msk), 1.0)
            return loss, (lp, ovf)

        (loss, (lp, ovf)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        return loss, optax.global_norm(grads), lp, ovf

    with mesh:
        l_full, g_full, lp_full = full_step(model, toks, mask)
        jax.block_until_ready((l_full, g_full, lp_full))
        t0 = time.perf_counter()
        l_full, g_full, lp_full = full_step(model, toks, mask)
        jax.block_until_ready((l_full, g_full, lp_full))
        full_s = time.perf_counter() - t0

        l_mask, g_mask, lp_mask, ovf = masked_step(model, toks, mask)
        jax.block_until_ready((l_mask, g_mask, lp_mask, ovf))
        t1 = time.perf_counter()
        l_mask, g_mask, lp_mask, ovf = masked_step(model, toks, mask)
        jax.block_until_ready((l_mask, g_mask, lp_mask, ovf))
        masked_s = time.perf_counter() - t1

    active = np.asarray(mask) > 0.0
    max_lp_diff = float(np.max(np.abs(np.asarray(lp_full)[active] - np.asarray(lp_mask)[active])))
    return {
        "seq_len": 32768,
        "batch_size": 2,
        "overflow_tokens": int(ovf),
        "loss_abs_diff": round(abs(float(l_full) - float(l_mask)), 8),
        "grad_norm_rel_diff": round(abs(float(g_full) - float(g_mask)) / max(abs(float(g_full)), 1e-8), 7),
        "max_abs_lp_diff": round(max_lp_diff, 8),
        "full_warm_s": round(full_s, 3),
        "masked_warm_s": round(masked_s, 3),
        "speedup_x": round(full_s / max(masked_s, 1e-6), 3),
    }


def run_trainer_step_bench(cfg: dict[str, Any], *, seq_len: int, batch_size: int, qkv_remat: str) -> dict[str, Any]:
    from flax import nnx
    from maxtext.utils import model_creation_utils

    if batch_size < 2 or batch_size % 2 != 0:
        raise ValueError(f"batch_size must be an even integer >= 2 for ici_fsdp_parallelism=2, got {batch_size}")
    per_dev = batch_size // 2  # fsdp=2 -> global_batch = 2 * per_device_batch_size
    mcfg = build_maxtext_rl_config(
        cfg,
        str(cfg["paths"]["orbax_items_path"]),
        max_target_length=seq_len,
        per_device_batch_size=per_dev,
        qkv_proj_remat=qkv_remat,
        gdn_in_proj_kernel_order=True,
    )
    model, mesh = model_creation_utils.from_pretrained(mcfg, wrap_with_tunix_adapter=True, tokenizer_pad_id=0)
    with mesh:
        optimizer = nnx.Optimizer(model, optax.adamw(learning_rate=5e-6), wrt=nnx.Param)
        preshard_optimizer_on_mesh(optimizer, mesh)
    fp32 = assert_fp32_trainer_and_opt(model, optimizer)
    toks, mask = _synthetic_sparse_batch(batch_size, seq_len, active_frac=0.15)
    max_active = ((int(seq_len * 0.16) + 1023) // 1024) * 1024

    trace_counter = [0]

    @nnx.jit(donate_argnums=(0, 1))
    def train_step(m: Any, opt: Any, x: jax.Array, msk: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        trace_counter[0] += 1

        def loss_fn(mod: Any) -> tuple[jax.Array, jax.Array]:
            lp, ovf = masked_fp32_sequence_logprobs(mod, x, msk, max_active_per_row=max_active, chunk_size=1024)
            loss = -jnp.sum(lp * msk) / jnp.maximum(jnp.sum(msk), 1.0)
            return loss, ovf

        (loss, ovf), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        opt.update(m, grads)
        return loss, optax.global_norm(grads), ovf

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

    warm_s = walls[-1]
    return {
        "seq_len": seq_len,
        "batch_size": batch_size,
        "qkv_proj_remat": qkv_remat,
        "fp32_contract": fp32,
        "step_walls_s": walls,
        "traces_per_step": traces,
        "warm_step_s": warm_s,
        "warm_tok_per_s": round((batch_size * seq_len) / max(warm_s, 1e-6), 2),
        "hbm": snapshot_hbm_gb(),
    }


def run_gdn_packing_parity(cfg: dict[str, Any], *, seg_a_len: int, seg_b_len: int, align_to: int) -> dict[str, Any]:
    from maxtext.utils import model_creation_utils

    bucket = 16384
    mcfg = build_maxtext_rl_config(
        cfg,
        str(cfg["paths"]["orbax_items_path"]),
        max_target_length=bucket,
        per_device_batch_size=1,
        qkv_proj_remat="remat",
        packing=True,
    )
    model, mesh = model_creation_utils.from_pretrained(mcfg, wrap_with_tunix_adapter=True, tokenizer_pad_id=0)
    rng = np.random.default_rng(19)
    seq_a = rng.integers(100, 50000, size=(seg_a_len,), dtype=np.int32).tolist()
    seq_b = rng.integers(100, 50000, size=(seg_b_len,), dtype=np.int32).tolist()

    packed = build_packed_batch([[seq_a, seq_b], [seq_a, seq_b]], bucket_len=bucket, align_to=align_to)
    unp_a = build_packed_batch([[seq_a], [seq_a]], bucket_len=bucket)
    unp_b = build_packed_batch([[seq_b], [seq_b]], bucket_len=bucket)

    with mesh:
        lp_p = np.asarray(
            chunked_fp32_sequence_logprobs(
                model,
                jnp.asarray(packed["token_ids"]),
                positions=jnp.asarray(packed["positions"]),
                decoder_segment_ids=jnp.asarray(packed["decoder_segment_ids"]),
                chunk_size=2048,
            )
        )[0]
        lp_a = np.asarray(
            chunked_fp32_sequence_logprobs(
                model,
                jnp.asarray(unp_a["token_ids"]),
                positions=jnp.asarray(unp_a["positions"]),
                decoder_segment_ids=jnp.asarray(unp_a["decoder_segment_ids"]),
                chunk_size=2048,
            )
        )[0]
        lp_b = np.asarray(
            chunked_fp32_sequence_logprobs(
                model,
                jnp.asarray(unp_b["token_ids"]),
                positions=jnp.asarray(unp_b["positions"]),
                decoder_segment_ids=jnp.asarray(unp_b["decoder_segment_ids"]),
                chunk_size=2048,
            )
        )[0]

    seg_b_start = int(np.argmax(packed["decoder_segment_ids"][0] == 2))
    diff_a = np.abs(lp_p[: seg_a_len - 1] - lp_a[: seg_a_len - 1])
    diff_b = np.abs(lp_p[seg_b_start : seg_b_start + seg_b_len - 1] - lp_b[: seg_b_len - 1])
    return {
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
    parser.add_argument("--seg-a-len", type=int, default=6101)
    parser.add_argument("--seg-b-len", type=int, default=6144)
    parser.add_argument("--align-to", type=int, default=1)
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_jax_xla_cache(cfg)

    if args.mode == "parity-32k":
        out = run_masked_parity_32k(cfg)
    elif args.mode == "gdn-packing":
        out = run_gdn_packing_parity(cfg, seg_a_len=args.seg_a_len, seg_b_len=args.seg_b_len, align_to=args.align_to)
    else:
        out = run_trainer_step_bench(cfg, seq_len=args.seq_len, batch_size=args.batch_size, qkv_remat=args.qkv_remat)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
