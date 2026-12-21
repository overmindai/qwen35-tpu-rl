"""CPU JAX unit tests verifying exact forward + backward gradient parity for masked FP32 lm_head & packing."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from qwen35_tpu_rl.masked_lm_head import (
    build_packed_batch,
    chunked_fp32_sequence_logprobs,
    masked_fp32_sequence_logprobs,
)


class _ToyLinearModel:
    """Minimal differentiable backbone + lm_head matching MaxText/Tunix's `skip_lm_head` API."""

    def __init__(self, embed: jax.Array, proj: jax.Array, lm_head: jax.Array) -> None:
        self.embed = embed
        self.proj = proj
        self.lm_head = lm_head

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
        h = self.embed[input_tokens]
        return jnp.tanh(h @ self.proj), None

    def compute_final_logits(self, hidden: jax.Array) -> jax.Array:
        return hidden @ self.lm_head


def _make_toy_params(vocab: int = 32, dim: int = 8) -> dict[str, jax.Array]:
    key = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(key, 3)
    return {
        "embed": jax.random.normal(k1, (vocab, dim), dtype=jnp.float32) * 0.2,
        "proj": jax.random.normal(k2, (dim, dim), dtype=jnp.float32) * 0.2,
        "lm_head": jax.random.normal(k3, (dim, vocab), dtype=jnp.float32) * 0.2,
    }


@pytest.mark.parametrize(
    "case_name,mask_rows",
    [
        (
            "sparse_with_token0",
            [[1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1], [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]],
        ),
        ("all_zero_row", [[0] * 15, [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0]]),
        ("full_dense", [[1] * 15, [1] * 15]),
    ],
)
def test_masked_lm_head_exact_forward_and_backward_parity(case_name: str, mask_rows: list[list[int]]) -> None:
    del case_name
    params = _make_toy_params()
    rng = np.random.default_rng(123)
    toks = jnp.asarray(rng.integers(1, 31, size=(2, 16), dtype=np.int32))
    mask = jnp.asarray(mask_rows, dtype=jnp.float32)

    def full_loss(p: dict[str, jax.Array]) -> tuple[jax.Array, jax.Array]:
        m = _ToyLinearModel(p["embed"], p["proj"], p["lm_head"])
        lp = chunked_fp32_sequence_logprobs(m, toks, chunk_size=4)
        loss = -jnp.sum(lp * mask) / jnp.maximum(jnp.sum(mask), 1.0)
        return loss, lp

    def masked_loss(p: dict[str, jax.Array]) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        m = _ToyLinearModel(p["embed"], p["proj"], p["lm_head"])
        lp, ovf = masked_fp32_sequence_logprobs(m, toks, mask, max_active_per_row=16, chunk_size=4)
        loss = -jnp.sum(lp * mask) / jnp.maximum(jnp.sum(mask), 1.0)
        return loss, (lp, ovf)

    (l_full, lp_full), g_full = jax.value_and_grad(full_loss, has_aux=True)(params)
    (l_mask, (lp_mask, ovf)), g_mask = jax.value_and_grad(masked_loss, has_aux=True)(params)

    assert int(ovf) == 0
    np.testing.assert_allclose(float(l_mask), float(l_full), rtol=1e-5, atol=1e-6)
    active = np.asarray(mask) > 0.0
    np.testing.assert_allclose(np.asarray(lp_mask)[active], np.asarray(lp_full)[active], rtol=1e-5, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(lp_mask)[~active], 0.0)
    for k in params:
        np.testing.assert_allclose(np.asarray(g_mask[k]), np.asarray(g_full[k]), rtol=1e-5, atol=1e-6)


def test_masked_lm_head_reports_overflow() -> None:
    params = _make_toy_params()
    m = _ToyLinearModel(params["embed"], params["proj"], params["lm_head"])
    toks = jnp.ones((2, 16), dtype=jnp.int32)
    mask = jnp.ones((2, 15), dtype=jnp.float32)
    _, ovf = masked_fp32_sequence_logprobs(m, toks, mask, max_active_per_row=4, chunk_size=4)
    assert int(ovf) == 22


def test_build_packed_batch_resets_positions_masks_boundaries_and_aligns() -> None:
    batch = build_packed_batch([[[10, 11, 12], [20, 21, 22, 23]]], bucket_len=16, align_to=8)
    assert batch["token_ids"].shape == (1, 16)
    # Segment 1 at 0..2, padding at 3..7, Segment 2 aligned to offset 8..11
    assert batch["decoder_segment_ids"][0].tolist()[:12] == [1, 1, 1, 0, 0, 0, 0, 0, 2, 2, 2, 2]
    assert batch["positions"][0].tolist()[:12] == [0, 1, 2, 0, 0, 0, 0, 0, 0, 1, 2, 3]
    # Loss mask active strictly inside segments (positions 0,1 and 8,9,10) and zero across every boundary
    expected_mask = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    assert batch["loss_mask"][0].tolist() == expected_mask
