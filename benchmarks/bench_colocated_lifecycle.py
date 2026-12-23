"""TPU v6e-8 benchmark: 5-step FP32 SFT warmup -> Orbax save -> colocated synthetic RLOO reload & weight sync.

Uses standard textbook unnormalized RLOO advantages (r_i - mean_{j!=i} r_j) and PPO-style clipping as a clean
open-source systems smoke test for single-host colocated KV/weight release, FP32 updates, and in-memory weight sync.
"""

from __future__ import annotations

import argparse
import dataclasses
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
    delete_jax_tree,
    masked_fp32_sequence_logprobs,
    offload_optimizer_state_to_host,
    preshard_optimizer_on_mesh,
    restore_optimizer_state_from_host,
    save_nnx_params_orbax,
)
from qwen35_tpu_rl.maxtext_sharding import (
    assert_fp32_trainer_and_opt,
    boot_maxtext_vllm_rollout,
    build_maxtext_rl_config,
    configure_jax_xla_cache,
    release_rollout_verified,
    snapshot_hbm_gb,
    stop_rollout,
)


def _rloo_advantages(rewards: jax.Array, group_size: int) -> jax.Array:
    """Standard leave-one-out baseline within each prompt group: A_i = r_i - mean_{j != i} r_j."""
    grouped = rewards.reshape(-1, group_size)
    g_sum = jnp.sum(grouped, axis=-1, keepdims=True)
    loo_mean = (g_sum - grouped) / max(group_size - 1, 1)
    return (grouped - loo_mean).reshape(-1)


def _param_fingerprint(model: Any) -> np.ndarray:
    """Sample 24 float32 scalars across start, middle, and final parameter leaves."""
    from flax import nnx

    leaves = [
        np.asarray(x, dtype=np.float32)
        for x in jax.tree_util.tree_leaves(nnx.state(model, nnx.Param))
        if hasattr(x, "dtype") and x.size >= 64
    ]
    picks = [leaves[0].ravel()[16:24], leaves[len(leaves) // 2].ravel()[:8], leaves[-1].ravel()[:8]]
    return np.concatenate(picks)


def _full_param_checksums(model: Any) -> list[tuple[tuple[int, ...], float]]:
    """Compute per-leaf L2 norms across all parameter leaves for optional full-tree reload checks."""
    from flax import nnx

    out: list[tuple[tuple[int, ...], float]] = []
    for x in jax.tree_util.tree_leaves(nnx.state(model, nnx.Param)):
        if hasattr(x, "dtype"):
            out.append((tuple(int(d) for d in x.shape), float(jnp.linalg.norm(x.astype(jnp.float32)))))
    return out


def run_sft_then_colocated_rloo(
    cfg: dict[str, Any],
    *,
    ckpt_dir: Path,
    rl_seq_len: int = 2048,
    rl_batch_size: int = 16,
    full_tree_check: bool = False,
    require_exact_release_keys: bool = False,
    offload_opt_state: bool = True,
) -> dict[str, Any]:
    from flax import nnx
    from maxtext.utils import model_creation_utils

    if rl_batch_size < 4 or rl_batch_size % 4 != 0:
        raise ValueError(f"rl_batch_size must be a multiple of 4 (group_size=4, fsdp=2), got {rl_batch_size}")

    # Phase A: 5-step FP32 SFT warmup (8k x B=4, qkv_proj=device) -> Orbax save
    sft_cfg = build_maxtext_rl_config(
        cfg,
        str(cfg["paths"]["orbax_items_path"]),
        max_target_length=8192,
        per_device_batch_size=2,
        qkv_proj_remat="device",
        gdn_in_proj_kernel_order=True,
    )
    sft_model, sft_mesh = model_creation_utils.from_pretrained(
        sft_cfg, wrap_with_tunix_adapter=True, tokenizer_pad_id=0
    )
    with sft_mesh:
        sft_opt = nnx.Optimizer(sft_model, optax.adamw(learning_rate=2e-5), wrt=nnx.Param)
        preshard_optimizer_on_mesh(sft_opt, sft_mesh)
    assert_fp32_trainer_and_opt(sft_model, sft_opt)

    rng = np.random.default_rng(42)
    sft_toks = jnp.asarray(rng.integers(100, 30000, size=(4, 8192), dtype=np.int32))
    sft_mask = jnp.zeros((4, 8191), dtype=jnp.float32).at[:, -308:].set(1.0)

    @nnx.jit(donate_argnums=(0, 1))
    def sft_step(m: Any, opt: Any, x: jax.Array, msk: jax.Array) -> tuple[jax.Array, jax.Array]:
        def loss_fn(mod: Any) -> tuple[jax.Array, jax.Array]:
            lp, ovf = masked_fp32_sequence_logprobs(mod, x, msk, max_active_per_row=512, chunk_size=512)
            return -jnp.sum(lp * msk) / jnp.maximum(jnp.sum(msk), 1.0), ovf

        (loss, ovf), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
        opt.update(m, grads)
        return loss, ovf

    sft_losses: list[float] = []
    with sft_mesh:
        for _ in range(5):
            loss, ovf = sft_step(sft_model, sft_opt, sft_toks, sft_mask)
            jax.block_until_ready((loss, ovf))
            if int(ovf) != 0:
                raise RuntimeError(f"SFT masked lm_head overflowed by {int(ovf)} active tokens")
            sft_losses.append(round(float(loss), 6))

    saved_fp = _param_fingerprint(sft_model)
    saved_norms = _full_param_checksums(sft_model) if full_tree_check else None
    t_save = time.perf_counter()
    saved_path = save_nnx_params_orbax(sft_model, ckpt_dir)
    save_s = round(time.perf_counter() - t_save, 3)
    del sft_model, sft_opt

    # Phase B: Reload SFT checkpoint into colocated vLLM + FP32 RLOO (hbm_util=0.78)
    rollout, actor, optimizer, tokenizer, rcfg, mesh = boot_maxtext_vllm_rollout(
        cfg,
        Path(cfg["paths"]["hf_model_dir"]),
        saved_path,
        layout_name="layout_a",
        enable_prefix_caching=True,
        hbm_utilization=float(cfg["rollout"]["hbm_utilization_colocated"]),
        trainer_weight_dtype="float32",
        create_optimizer_first=True,
        learning_rate=5e-6,
    )
    try:
        reload_max_diff = float(np.max(np.abs(_param_fingerprint(actor) - saved_fp)))
        full_tree_norm_max_diff: float | None = None
        if saved_norms is not None:
            reloaded_norms = _full_param_checksums(actor)
            full_tree_norm_max_diff = max(
                abs(a[1] - b[1]) for a, b in zip(saved_norms, reloaded_norms, strict=True)
            )
        boot_hbm = snapshot_hbm_gb()
        with mesh:
            preshard_optimizer_on_mesh(optimizer, mesh)
        assert_fp32_trainer_and_opt(actor, optimizer)

        probe_cfg = dataclasses.replace(
            rcfg, max_tokens_to_generate=32, temperature=0.0, top_p=1.0, return_logprobs=True
        )
        probe_out_before = rollout.generate(
            ["Explain why gradient checkpointing saves memory."], rollout_config=probe_cfg
        )
        lp_before = np.asarray(probe_out_before.logprobs[0], dtype=np.float32)

        rl_active = min(512, rl_seq_len - 1)
        rl_max_active = ((rl_active + 511) // 512) * 512
        rl_toks = jnp.asarray(rng.integers(100, 30000, size=(rl_batch_size, rl_seq_len), dtype=np.int32))
        rl_mask = jnp.zeros((rl_batch_size, rl_seq_len - 1), dtype=jnp.float32).at[:, -rl_active:].set(1.0)
        old_lp = jnp.full((rl_batch_size, rl_seq_len - 1), -2.5, dtype=jnp.float32)
        adv = _rloo_advantages(
            jnp.asarray([1.0, 0.0, 0.0, 1.0] * (rl_batch_size // 4), dtype=jnp.float32), group_size=4
        )

        @nnx.jit
        def rloo_grads(
            m: Any, x: jax.Array, msk: jax.Array, beh_lp: jax.Array, adv_vec: jax.Array
        ) -> tuple[jax.Array, jax.Array, Any]:
            def loss_fn(mod: Any) -> tuple[jax.Array, jax.Array]:
                cur_lp, ovf = masked_fp32_sequence_logprobs(
                    mod, x, msk, max_active_per_row=rl_max_active, chunk_size=512
                )
                ratio = jnp.exp(jnp.clip(cur_lp - beh_lp, -20.0, 20.0))
                clipped = jnp.clip(ratio, 0.8, 1.2)
                pg = -jnp.minimum(ratio * adv_vec[:, None], clipped * adv_vec[:, None])
                return jnp.sum(pg * msk) / jnp.maximum(jnp.sum(msk), 1.0), ovf

            (loss, ovf), grads = nnx.value_and_grad(loss_fn, has_aux=True)(m)
            return loss, ovf, grads

        @nnx.jit(donate_argnums=(0, 1, 2))
        def apply_rloo_grads(m: Any, opt: Any, grads: Any) -> jax.Array:
            opt.update(m, grads)
            return optax.global_norm(grads).astype(jnp.float32)

        host_opt_snap: Any = offload_optimizer_state_to_host(optimizer) if offload_opt_state else None
        step_records: list[dict[str, Any]] = []
        for step_i in range(1, 4):
            rel = release_rollout_verified(
                rollout,
                actor,
                min_drop_gb=float(cfg["rollout"]["min_release_hbm_drop_gb"]),
                require_exact_target_match=require_exact_release_keys,
            )
            t0 = time.perf_counter()
            grads: Any = None
            with mesh:
                try:
                    loss, ovf, grads = rloo_grads(actor, rl_toks, rl_mask, old_lp, adv)
                    jax.block_until_ready((loss, ovf))
                    if int(ovf) != 0:
                        raise RuntimeError(f"RLOO masked lm_head overflowed by {int(ovf)} active tokens")
                    if host_opt_snap is not None:
                        restore_optimizer_state_from_host(optimizer, host_opt_snap)
                        host_opt_snap = None
                    gnorm = apply_rloo_grads(actor, optimizer, grads)
                    jax.block_until_ready(gnorm)
                finally:
                    delete_jax_tree(grads)
                    grads = None
                    if offload_opt_state and host_opt_snap is None:
                        host_opt_snap = offload_optimizer_state_to_host(optimizer)
            train_s = round(time.perf_counter() - t0, 3)

            t_sync = time.perf_counter()
            rollout.update_params(nnx.state(actor, nnx.Param))
            rollout.restore_after_training()
            sync_s = round(time.perf_counter() - t_sync, 3)
            step_records.append(
                {
                    "step": step_i,
                    "loss": round(float(loss), 6),
                    "matched_param_keys": rel["matched_param_keys"],
                    "expected_target_keys": rel["expected_target_keys"],
                    "missing_target_keys_count": rel["missing_target_keys_count"],
                    "hbm_freed_gb": rel["hbm_freed_gb"],
                    "train_s": train_s,
                    "weight_sync_s": sync_s,
                    "opt_state_offloaded": offload_opt_state,
                    "hbm_after_restore": snapshot_hbm_gb(),
                }
            )

        probe_out_after = rollout.generate(
            ["Explain why gradient checkpointing saves memory."], rollout_config=probe_cfg
        )
        lp_after = np.asarray(probe_out_after.logprobs[0], dtype=np.float32)
        n_cmp = min(len(lp_before), len(lp_after))
        lp_shift = float(np.max(np.abs(lp_after[:n_cmp] - lp_before[:n_cmp])))
        in_use_seq = [r["hbm_after_restore"]["total_in_use_gb"] for r in step_records]
        return {
            "sft_losses": sft_losses,
            "orbax_save_s": save_s,
            "sampled_24_values_max_diff": reload_max_diff,
            "full_tree_norm_max_diff": full_tree_norm_max_diff,
            "boot_hbm": boot_hbm,
            "post_sync_lp_shift": round(lp_shift, 6),
            "hbm_drift_gb": round(max(in_use_seq) - min(in_use_seq), 3),
            "steps": step_records,
        }
    finally:
        stop_rollout(rollout)


def main() -> None:
    parser = argparse.ArgumentParser(description="TPU v6e-8 SFT -> Orbax -> Colocated RLOO lifecycle benchmark")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--ckpt-dir", type=Path, default=Path("/dev/shm/qwen35_sft_ckpt/0/items"))
    parser.add_argument("--rl-seq-len", type=int, default=2048)
    parser.add_argument("--rl-batch-size", type=int, default=16)
    parser.add_argument("--full-tree-check", action="store_true")
    parser.add_argument("--require-exact-release-keys", action="store_true")
    parser.add_argument(
        "--offload-opt-state",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Offload FP32 AdamW OptState to host RAM between updates (-8.32 GiB/chip on v6e-8).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_jax_xla_cache(cfg)
    print(
        json.dumps(
            run_sft_then_colocated_rloo(
                cfg,
                ckpt_dir=args.ckpt_dir,
                rl_seq_len=args.rl_seq_len,
                rl_batch_size=args.rl_batch_size,
                full_tree_check=args.full_tree_check,
                require_exact_release_keys=args.require_exact_release_keys,
                offload_opt_state=args.offload_opt_state,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
