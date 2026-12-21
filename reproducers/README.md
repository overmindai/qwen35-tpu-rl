# Upstream TPU Ecosystem Reproducer Notes (`v6e-8`, `Qwen/Qwen3.5-9B`)

Structured findings and minimal reproducer recipes observed on single-host Cloud TPU Trillium `v6e-8` (`v2-alpha-tpuv6e`, `31.24 GiB/chip` usable HBM) using the pinned overlay quintet in `configs/v6e_qwen35_9b.yaml`:
- `AI-Hypercomputer/maxtext@ff317a9e8767`
- `google/tunix@f7a8f211c203`
- `vllm-project/tpu-inference@56fa4c606983`
- `vllm-project/vllm@4a1620a09aba`
- `openxla/tokamax` (`tokamax==0.0.19`)

---

## 1. MaxText (`base.yml` vs. `rl.yml` 32k FP32 Sharding & `decoder_layer_input=offload` XLA Bug)

- **Observed:** Initializing `qwen3.5-9b` at `max_target_length=32768`, `weight_dtype=float32`, `ici_tensor_parallelism=4`, `ici_fsdp_parallelism=2` from `base.yml` overflows HBM (`37.56 GiB/chip` temporary allocations) under `remat_policy=custom`/`full`, while `decoder_layer_input=offload` hits an XLA compiler failure on nested scan bitcasts across memory space `S(5)`.
- **Root cause & fix:** `src/maxtext/configs/post_train/rl.yml` adds `logical_axis_rules` sharding `activation_embed`, `activation_embed_attn`, `activation_vocab`, `embed_vocab`, and `gdn_head` across `tensor` + `fsdp`. Inheriting `rl.yml` with `decoder_layer_input=device` drops 32k FP32 persistent PJRT residency to **`12.74 GiB/chip`** (`109.45 GB` decimal total) with scoped XLA HLO temporaries fitting under `31.24 GiB/chip`.
- **Additional Qwen3.5 remat nuance:** Qwen3.5's 24 Gated DeltaNet layers tag their fused input projection as `"qkv_proj"` rather than `"query_proj"`/`"key_proj"`/`"value_proj"`. Setting `qkv_proj=device` at `<= 32,768` tokens/microbatch and `qkv_proj=remat` at `65,536` tokens/microbatch is required to control GDN rematerialization cleanly.
- **Reproduce:** `python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 --qkv-remat remat`

---

## 2. MaxText / Tunix (`release_for_training` Nested-Scan Key Mismatch)

- **Observed:** Calling `MaxTextVllmRollout.release_for_training(free_weights=True, src_state=nnx.state(actor_model, nnx.Param))` on a scanned `qwen3.5-9b` actor fails to match the unrolled `'model'`-prefixed parameter keys inside `rollout._sampler.transformer_state`, leaving rollout weights resident in HBM.
- **Workaround:** Unroll scanned layers via `unroll_nested_block_scan(nnx.state(actor_model, nnx.Param))` and align the leading prefix tuple to match `rollout._sampler.transformer_state` (`build_release_src_state` in `src/qwen35_tpu_rl/maxtext_sharding.py`). This matches all **`379`** parameter keys and frees **`63.6–81.8 GiB`** (`68.3–87.9 GB` decimal) cleanly with `0.000 GB` drift across steps.
- **Reproduce:** `python benchmarks/bench_colocated_lifecycle.py`

---

## 3. Tokamax / MaxText (Non-64-Aligned GDN Sequence Packing Drift)

- **Observed:** Packing two sequences into one `16,384`-token row (`packing=true`, reset `positions`, explicit `decoder_segment_ids`) where segment 1 has non-64-aligned length (`seg_a = 6101`, `6101 % 64 = 21`, followed by `seg_b = 6144`):
  - `seg_a` matches unpacked FP32 logprobs with **`0.0`** max error.
  - `seg_b` shows no catastrophic divergence, but exhibits **`0.00975`** median, **`0.0452`** p99, **`0.0577`** first-16-token max, and **`0.1219`** overall max BF16 logprob drift relative to unpacked evaluation.
- **Hypothesis to verify:** Padding packed segment start offsets to a `64`-token (`gdn_chunk_size`) boundary (`align_to=64` in `build_packed_batch`) eliminates cross-chunk GDN state bleed and brings `seg_b` drift `< 1e-3`.
- **Reproduce:**
  ```bash
  # Unaligned control (reproduces 0.00975 med / 0.1219 max drift)
  python benchmarks/bench_fp32_trainer_hbm.py --mode gdn-packing --seg-a-len 6101 --align-to 1
  # 64-token aligned control
  python benchmarks/bench_fp32_trainer_hbm.py --mode gdn-packing --seg-a-len 6101 --align-to 64
  ```

---

## 4. Flax NNX / XLA (One-Time Step-2 Trace Under `nnx.jit(donate_argnums=(0, 1))`)

- **Observed:** Even after explicitly replicating scalar AdamW optimizer leaves (`step`, `opt_state[0].count`) onto `NamedSharding(mesh, P())`, a single extra XLA trace (`18–51 s`) occurs on Step 2 before Steps `3, 4, 5+` settle to **`0`** traces (`2.66 s` / `3.48 s`).
- **Likely cause:** XLA's `AUTO` sharding normalization changes the concrete layout of donated `mu`/`nu` optimizer buffers after Step 1's output, causing a single cache miss on Step 2.
- **Workaround:** Execute one dummy zero-LR warmup step at trainer startup so timed training steps pay `0` recompilations.

---

## 5. TPU VM Host Note (`v2-alpha-tpuv6e` + Shielded VM Secure Boot)

- Enabling Shielded VM Secure Boot on `v2-alpha-tpuv6e` activates Linux kernel integrity lockdown, causing `vbar_control_agent` to fail with `EPERM` when `mmap`-ing `/sys/bus/pci/devices/*/resource4`. Provision `v6e-8` VMs without `--shielded-secure-boot`.
