"""Pure-FP32 masked lm_head, sequence packing, optimizer pre-sharding, and Orbax checkpoint utilities.

Helpers keep master parameters, AdamW moments, and output-head log-softmax in FP32 while gathering
active loss positions before projection.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


def chunked_fp32_sequence_logprobs(
    model: Any,
    token_ids: jax.Array,
    *,
    chunk_size: int = 4096,
    positions: jax.Array | None = None,
    decoder_segment_ids: jax.Array | None = None,
    pad_id: int = 0,
) -> jax.Array:
    """Compute exact FP32 next-token logprobs across every position using a checkpointed chunked scan.

    Returns float32 `[B, L - 1]`.
    """
    bsz, seq_len = token_ids.shape
    pred_len = seq_len - 1
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")

    pos = (
        jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
        if positions is None
        else positions
    )
    seg = jnp.where(token_ids != pad_id, 1, 0).astype(jnp.int32) if decoder_segment_ids is None else decoder_segment_ids
    hidden, _ = model(
        input_tokens=token_ids,
        positions=pos,
        cache=None,
        attention_mask=None,
        decoder_segment_ids=seg,
        skip_lm_head=True,
    )
    hidden_pred = hidden[:, :-1, :]  # [B, L-1, D]
    target_ids = token_ids[:, 1:]  # [B, L-1]

    pad_rem = (-pred_len) % chunk_size
    if pad_rem:
        hidden_pred = jnp.pad(hidden_pred, ((0, 0), (0, pad_rem), (0, 0)))
        target_ids = jnp.pad(target_ids, ((0, 0), (0, pad_rem)))
    eff_len = pred_len + pad_rem
    n_chunks = eff_len // chunk_size
    h_chunks = hidden_pred.reshape(bsz, n_chunks, chunk_size, -1)
    t_chunks = target_ids.reshape(bsz, n_chunks, chunk_size)

    @jax.checkpoint
    def _chunk_fn(_carry: None, pair: tuple[jax.Array, jax.Array]) -> tuple[None, jax.Array]:
        h_c, t_c = pair
        logits_fp32 = model.compute_final_logits(h_c).astype(jnp.float32)
        lp = jax.nn.log_softmax(logits_fp32, axis=-1)
        gathered = jnp.take_along_axis(lp, t_c[..., None], axis=-1).squeeze(-1)
        return None, gathered

    _, lp_chunks = jax.lax.scan(_chunk_fn, None, (jnp.swapaxes(h_chunks, 0, 1), jnp.swapaxes(t_chunks, 0, 1)))
    return jnp.swapaxes(lp_chunks, 0, 1).reshape(bsz, eff_len)[:, :pred_len]


def masked_fp32_sequence_logprobs(
    model: Any,
    token_ids: jax.Array,
    loss_mask: jax.Array,
    *,
    max_active_per_row: int,
    chunk_size: int = 1024,
    positions: jax.Array | None = None,
    decoder_segment_ids: jax.Array | None = None,
    pad_id: int = 0,
) -> tuple[jax.Array, jax.Array]:
    """Compute FP32 per-token logprobs only at `loss_mask > 0` positions with static XLA shapes.

    In multi-turn SFT/RL where 80-90% of a 16k-32k sequence is prompt or tool observation (`loss_mask == 0`),
    gathering only active positions per row before the 248,320-way FP32 output head cuts lm_head FLOPs by
    5-8x. The gather-before-projection transform is algebraically equivalent to masking after projection:
    in pure FP32 on CPU it matches the full projection to `< 1e-5` on every gradient leaf, while on TPU
    with BF16 hidden states different chunk sizes can alter MXU reduction order (see `reproducers/README.md`).

    Key TPU systems details:
      1. Appends one dummy column at index `pred_len` so unused `fill_value=pred_len` slots never collide
         with real token index 0 during scatter-add.
      2. Uses `jax.vmap` over batch axis 0 for gather and scatter so `fsdp` keeps indexing shard-local
         instead of all-gathering hidden states across chips.
      3. Wraps each scan chunk in `@jax.checkpoint` so backward FP32 softmax VJP residuals stay bounded
         to one chunk instead of stacking across `n_chunks`.

    Returns:
      (logprobs_full, overflow_tokens):
        - logprobs_full: float32 `[B, L - 1]`, FP32 logprobs where `loss_mask > 0` and 0.0 elsewhere.
        - overflow_tokens: int32 scalar count of active tokens exceeding the padded cap (must be 0).
    """
    bsz, seq_len = token_ids.shape
    pred_len = seq_len - 1
    if max_active_per_row <= 0:
        raise ValueError(f"max_active_per_row must be > 0, got {max_active_per_row}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")

    pos = (
        jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
        if positions is None
        else positions
    )
    seg = jnp.where(token_ids != pad_id, 1, 0).astype(jnp.int32) if decoder_segment_ids is None else decoder_segment_ids
    hidden, _ = model(
        input_tokens=token_ids,
        positions=pos,
        cache=None,
        attention_mask=None,
        decoder_segment_ids=seg,
        skip_lm_head=True,
    )

    hidden_pred = hidden[:, :-1, :]  # [B, L-1, D]
    target_ids = token_ids[:, 1:]  # [B, L-1]
    active_bool = jnp.asarray(loss_mask, dtype=jnp.float32) > 0.0  # [B, L-1]

    eff_k = ((int(max_active_per_row) + chunk_size - 1) // chunk_size) * chunk_size
    row_counts = jnp.sum(active_bool.astype(jnp.int32), axis=-1)  # [B]
    overflow = jnp.sum(jnp.maximum(row_counts - eff_k, 0))

    # Append 1 dummy column at index `pred_len` so fill_value=pred_len slots never touch token 0.
    hidden_pad = jnp.pad(hidden_pred, ((0, 0), (0, 1), (0, 0)))
    target_pad = jnp.pad(target_ids, ((0, 0), (0, 1)))

    def _row_nonzero(row_m: jax.Array) -> jax.Array:
        return jnp.nonzero(row_m, size=eff_k, fill_value=pred_len)[0].astype(jnp.int32)

    gather_idx = jax.vmap(_row_nonzero)(active_bool)  # [B, eff_k]
    valid_slot = jnp.arange(eff_k, dtype=jnp.int32)[None, :] < row_counts[:, None]  # [B, eff_k]

    gathered_h = jax.vmap(lambda h_r, idx_r: h_r[idx_r])(hidden_pad, gather_idx)  # [B, eff_k, D]
    gathered_t = jax.vmap(lambda t_r, idx_r: t_r[idx_r])(target_pad, gather_idx)  # [B, eff_k]

    n_chunks = eff_k // chunk_size
    h_chunks = gathered_h.reshape(bsz, n_chunks, chunk_size, -1)
    t_chunks = gathered_t.reshape(bsz, n_chunks, chunk_size)

    @jax.checkpoint
    def _chunk_fn(_carry: None, pair: tuple[jax.Array, jax.Array]) -> tuple[None, jax.Array]:
        h_c, t_c = pair
        logits_fp32 = model.compute_final_logits(h_c).astype(jnp.float32)
        lp = jax.nn.log_softmax(logits_fp32, axis=-1)
        gathered = jnp.take_along_axis(lp, t_c[..., None], axis=-1).squeeze(-1)
        return None, gathered

    _, lp_chunks = jax.lax.scan(_chunk_fn, None, (jnp.swapaxes(h_chunks, 0, 1), jnp.swapaxes(t_chunks, 0, 1)))
    lp_compact = jnp.swapaxes(lp_chunks, 0, 1).reshape(bsz, eff_k)
    lp_masked = jnp.where(valid_slot, lp_compact, 0.0)

    out_buf = jax.vmap(lambda idx_r, lp_r: jnp.zeros((pred_len + 1,), dtype=jnp.float32).at[idx_r].add(lp_r))(
        gather_idx, lp_masked
    )
    return out_buf[:, :pred_len], overflow


def build_packed_batch(
    rows_of_sequences: Sequence[Sequence[Sequence[int]]],
    *,
    bucket_len: int,
    pad_id: int = 0,
    rows_of_masks: Sequence[Sequence[Sequence[int]]] | None = None,
    align_to: int = 1,
) -> dict[str, np.ndarray]:
    """Pack multiple sequences per row into static `[B, bucket_len]` with reset positions and segment IDs.

    Set `align_to=64` (matching `gdn_chunk_size=64`) to align every packed segment's start index to a
    64-token chunk boundary with zero-segment padding between segments.
    """
    bsz = len(rows_of_sequences)
    if bsz == 0:
        raise ValueError("rows_of_sequences must be non-empty")
    if align_to <= 0:
        raise ValueError(f"align_to must be > 0, got {align_to}")

    tok_arr = np.full((bsz, bucket_len), pad_id, dtype=np.int32)
    pos_arr = np.zeros((bsz, bucket_len), dtype=np.int32)
    seg_arr = np.zeros((bsz, bucket_len), dtype=np.int32)
    mask_arr = np.zeros((bsz, bucket_len - 1), dtype=np.float32)

    for b, seqs in enumerate(rows_of_sequences):
        cursor = 0
        row_masks = rows_of_masks[b] if rows_of_masks is not None else None
        for s_idx, seq in enumerate(seqs, start=1):
            n = len(seq)
            if n == 0:
                continue
            if align_to > 1 and cursor % align_to != 0:
                cursor += align_to - (cursor % align_to)
            if cursor + n > bucket_len:
                raise ValueError(f"Row {b} packed length {cursor + n} exceeds bucket_len={bucket_len}")
            tok_arr[b, cursor : cursor + n] = np.asarray(seq, dtype=np.int32)
            pos_arr[b, cursor : cursor + n] = np.arange(n, dtype=np.int32)
            seg_arr[b, cursor : cursor + n] = s_idx
            if n > 1:
                if row_masks is not None:
                    sm = np.asarray(row_masks[s_idx - 1], dtype=np.float32)
                    if sm.shape[0] != n - 1:
                        raise ValueError(f"Expected mask len {n - 1} for row {b} seg {s_idx}, got {sm.shape[0]}")
                    mask_arr[b, cursor : cursor + n - 1] = sm
                else:
                    mask_arr[b, cursor : cursor + n - 1] = 1.0
            cursor += n

    same_seg = (seg_arr[:, :-1] > 0) & (seg_arr[:, :-1] == seg_arr[:, 1:])
    mask_arr = np.where(same_seg, mask_arr, 0.0).astype(np.float32)
    return {
        "token_ids": tok_arr,
        "positions": pos_arr,
        "decoder_segment_ids": seg_arr,
        "loss_mask": mask_arr,
    }


def preshard_optimizer_on_mesh(optimizer: Any, mesh: Any) -> dict[str, Any]:
    """Replicate unsharded scalar optimizer leaves (e.g., AdamW `step`/`count`) onto `NamedSharding(mesh, P())`.

    Note: On live v6e-8 runs, a single Step-2 trace still occurs once under `nnx.jit(donate_argnums=(0, 1))`
    while XLA normalizes AUTO sharding layouts on donated `mu`/`nu` buffers; Steps 3+ execute with 0 traces.
    """
    from flax import nnx
    from jax.sharding import NamedSharding, PartitionSpec

    rep = NamedSharding(mesh, PartitionSpec())
    _, state = nnx.split(optimizer)
    fixed_paths: list[str] = []

    def _align(path: tuple[Any, ...], leaf: Any) -> Any:
        if isinstance(leaf, jax.Array):
            sh = getattr(leaf, "sharding", None)
            if not isinstance(sh, NamedSharding) or getattr(sh, "mesh", None) != mesh:
                fixed_paths.append("/".join(str(p) for p in path))
                return jax.device_put(leaf, rep)
        return leaf

    aligned = jax.tree_util.tree_map_with_path(_align, state)
    nnx.update(optimizer, aligned)
    return {"presharded_leaf_count": len(fixed_paths), "presharded_paths": fixed_paths[:16]}


class _HostOptLeaf:
    """Host-RAM snapshot of a single optimizer state leaf paired with its original TPU sharding."""

    __slots__ = ("value", "sharding")

    def __init__(self, value: np.ndarray, sharding: Any) -> None:
        self.value = value
        self.sharding = sharding


def delete_jax_tree(tree: Any) -> int:
    """Deterministically free HBM buffers for all live JAX arrays in a pytree."""
    if tree is None:
        return 0
    deleted = 0
    for leaf in jax.tree_util.tree_leaves(tree):
        del_fn = getattr(leaf, "delete", None)
        if not callable(del_fn):
            continue
        is_del = getattr(leaf, "is_deleted", None)
        try:
            if callable(is_del) and is_del():
                continue
            del_fn()
            deleted += 1
        except Exception:
            pass
    return deleted


def _get_optimizer_state_filter(nnx_mod: Any) -> Any:
    return getattr(nnx_mod, "OptimizerState", None) or getattr(getattr(nnx_mod, "optimizer", None), "OptState", None)


def offload_optimizer_state_to_host(optimizer: Any) -> Any | None:
    """Move FP32 AdamW OptState (`mu`/`nu`/`count`/`step`) to host RAM and immediately free HBM.

    Preserves bit-exact FP32 optimizer math while reclaiming ~8.32 GiB/chip (~66.6 GiB host-wide
    on `v6e-8` for Qwen3.5-9B) during colocated backward passes and vLLM KV cache restoration.
    Works around XLA's `S(5)` nested-scan activation-offload bitcast error on scanned GDN layers.
    """
    if optimizer is None:
        return None
    from flax import nnx

    opt_filter = _get_optimizer_state_filter(nnx)
    state = nnx.state(optimizer, opt_filter) if opt_filter is not None else nnx.state(optimizer)
    offloaded_any = False

    def _to_host(leaf: Any) -> Any:
        nonlocal offloaded_any
        sh = getattr(leaf, "sharding", None)
        del_fn = getattr(leaf, "delete", None)
        if sh is None or not callable(del_fn):
            return leaf
        is_del = getattr(leaf, "is_deleted", None)
        if callable(is_del) and is_del():
            return leaf
        host_val = np.array(jax.device_get(leaf), copy=True)
        del_fn()
        offloaded_any = True
        return _HostOptLeaf(host_val, sh)

    snapshot = jax.tree_util.tree_map(_to_host, state)
    return snapshot if offloaded_any else None


def restore_optimizer_state_from_host(optimizer: Any, snapshot: Any | None) -> None:
    """Restore bit-exact FP32 AdamW OptState leaves from host RAM back to their original HBM shardings."""
    if optimizer is None or snapshot is None:
        return
    from flax import nnx

    def _from_host(item: Any) -> Any:
        if isinstance(item, _HostOptLeaf):
            return jax.device_put(item.value, item.sharding)
        return item

    restored = jax.tree_util.tree_map(
        _from_host,
        snapshot,
        is_leaf=lambda x: isinstance(x, _HostOptLeaf),
    )
    nnx.update(optimizer, restored)


def save_nnx_params_orbax(model: Any, save_dir: Path | str) -> str:
    """Save NNX model parameters in MaxText `from_pretrained`-compatible pure-dict Orbax format."""
    import orbax.checkpoint as ocp
    from flax import nnx

    dest = Path(save_dir)
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    pure_params = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    with ocp.StandardCheckpointer() as ckptr:
        ckptr.save(str(dest), pure_params)
        ckptr.wait_until_finished()
    return str(dest)
