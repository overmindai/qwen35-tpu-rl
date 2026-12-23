# Reproducing the Single-Host Measurements & Follow-Up Controls

Exact scalar telemetry from our `v6e-8` runs lives in [../results/](../results/README.md). The benchmark CLIs under `benchmarks/` reproduce those mechanisms and provide controlled diagnostics across HBM rematerialization, FP32 `OptState` host-RAM offload, matched-chunk masked-head parity, GDN sequence-packing isolation, release key-set auditing, and hybrid prefix-caching stress tests.

## Host and Runtime

Use the matched 4-repo overlay pins in [../configs/v6e_qwen35_9b.yaml](../configs/v6e_qwen35_9b.yaml): MaxText `0.2.7` base image with MaxText `ff317a9e8767`, Tunix `f7a8f211c203`, `tpu-inference` `56fa4c606983`, vLLM `4a1620a09aba`, and `openxla/tokamax` `0.0.19` on one Trillium `v6e-8` host (`31.24 GiB/chip` usable).

- **Shielded VM Secure Boot (`v2-alpha-tpuv6e`):** Enabling `--shielded-secure-boot` activates Linux kernel integrity lockdown, causing `vbar_control_agent` to fail with `EPERM` when `mmap`-ing `/sys/bus/pci/devices/*/resource4`. Provision `v6e-8` VMs on a runtime configuration compatible with PCI BAR access and your host security policy.
- **Shared XLA Cache:** `scripts/setup_tpu_vm.sh` exports `JAX_COMPILATION_CACHE_DIR`, `VLLM_XLA_CACHE_PATH`, and `TPU_XLA_CACHE_URI` into the container. In our `8k` reload probe, the inner first-step reload took `6.709 s` (`24.374 s` full process wall time, excluding VM provisioning).

## 1. Paired Projection Policies (2×2 Isolation) & XLA `S(5)` Offload ICE

```bash
# Replicate original paired toggle (all four projection flags together):
python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 --qkv-remat remat
python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 --qkv-remat device

# Isolate the 8 full-attention layers from the 24 GDN layers (qkv_proj):
python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 --attn-proj-remat device --qkv-remat remat
python benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 --attn-proj-remat remat --qkv-remat device
```

- **XLA `S(5)` nested-scan bitcast ICE:** MaxText's default `rl.yml` sets `decoder_layer_input="offload"`. On scanned Qwen3.5 GDN blocks (`scan_layers=true`), XLA raises a post-optimization internal error: `Bitcast cannot have different memory spaces of output (5) and operand (0)` on `bf16[8,3,1,8192,1024]`. Avoid activation host-offload on scanned GDN layers; use `remat_policy="full"` paired with **FP32 AdamW `OptState` host-RAM offload** (`offload_optimizer_state_to_host` / `restore_optimizer_state_from_host`), which reclaims `8.32 GiB/chip` (`16.89 GiB/chip` standalone / `29.34 GiB/chip` colocated `2 × 32,768` peak; see `results/colocated_32k_rloo_metrics.json`).
- **Step-2 retrace & memory accounting:** Even after replicating scalar AdamW leaves (`step`/`count`) onto `NamedSharding(mesh, P())`, donated-buffer `@nnx.jit(donate_argnums=(0, 1))` steps trace once on Step 2 before stabilizing at `0` traces on Steps 3+. `peak_bytes_in_use` reflects persistent PJRT allocator residency and cannot be subtracted from `31.24 GiB/chip` to infer XLA's scoped HLO temporary arena (`35.66–38.83 GiB/chip` on failed cells).

## 2. Masked FP32 Output Head (Matched Chunk Control)

```bash
python benchmarks/bench_fp32_trainer_hbm.py --mode parity-32k --full-chunk-size 1024 --masked-chunk-size 1024
```

In our `32k × 2` run (`results/overnight_v6e_metrics.json`), `full` used chunk `4,096` and `masked` used chunk `1,024`: `loss_abs_diff = 9.5e-7` passed (`< 1e-5`), while `max_abs_lp_diff = 0.00218` and `grad_norm_rel_diff = 1.42e-4` missed `1e-4` (`passed: false`). CPU FP32 unit tests (`tests/test_masked_lm_head.py`) match to `< 1e-5` across every gradient leaf; running `--mode parity-32k` with matched `1,024`-token chunks isolates BF16-hidden / MXU tiling reduction order from any masking discrepancy.

## 3. GDN Sequence Packing (`packing=False` Root Cause & Controls)

```bash
# Primary scientific control: hold B fixed at offset 6,101 and replace only A -> A' (same length):
python benchmarks/bench_fp32_trainer_hbm.py --mode gdn-packing --control substitute-a --seg-a-len 6101 --seg-b-len 6144 --align-to 1

# Offset/alignment comparison (packed vs unpacked, with optional 64-token alignment padding):
python benchmarks/bench_fp32_trainer_hbm.py --mode gdn-packing --control offset --seg-a-len 6101 --seg-b-len 6144 --align-to 64
```

- **Dec 22 64-token control (`results/colocated_32k_rloo_metrics.json`):** With `gdn_chunk_size=64` and `packing=False`, packing two 64-token sequences (`A`, `B`) into one row produced `0.0` max logprob diff on `A` and **`3.54398` nats** max diff on `B` (`packing_safe_for_gdn: false`).
- **Root cause in MaxText `main`:** `src/maxtext/models/qwen3.py:1495` computes `use_packed_segments = decoder_segment_ids is not None and (model_mode != MODEL_MODE_TRAIN or getattr(cfg, "packing", True))`, silently dropping caller-supplied `decoder_segment_ids` during training whenever `packing=False` — while full-attention layers (`attentions.py`) still mask cross-segment attention. `src/maxtext/kernels/attention/tokamax_gdn.py:162` *does* accept `segment_ids` when `packing=True`; keep 1-sequence-per-row unless `packing=True` is enabled and re-verified on this control.

## 4. Nested-Scan Memory Handoff, `OptState` Offload & Checkpoint Reload

```bash
python benchmarks/bench_colocated_lifecycle.py \
  --rl-seq-len 2048 --rl-batch-size 16 \
  --offload-opt-state --full-tree-check --require-exact-release-keys
```

`align_release_key_tree` unrolls scanned actor parameters via `unroll_nested_block_scan`, infers the sampler's leading path prefix, and reports exact `matched_keys`, `expected_target_keys`, `missing_target_keys_count`, and `extra_src_keys_count`. Passing `--offload-opt-state` (default) moves FP32 AdamW `OptState` leaves to host RAM and calls `delete_jax_tree` on temporary gradients between optimizer updates, freeing `8.32 GiB/chip` on `v6e-8` while preserving bit-exact FP32 updates (verified on CPU in `tests/test_masked_lm_head.py`).

## 5. Hybrid Prefix Caching Parity & Post-Sync Certification

```bash
python benchmarks/bench_prefix_cache_parity.py --mode stress --layout layout_a_serving --batch-sizes 64,96
python benchmarks/bench_prefix_cache_parity.py --mode parity
python benchmarks/bench_prefix_cache_parity.py --mode flush
```

- **Dec 22 non-evicting FP32 oracle certification (`results/colocated_32k_rloo_metrics.json`):** On `MaxTextForCausalLM` + `tpu-inference@56fa4c60` (`attn_dp=2, model=4`, `PC=ON`), scoring live BF16 rollout logprobs directly against the uncached FP32 MaxText trainer gave `train_infer_kl = 0.000173` (`ratio_in_band_frac = 0.999808`) pre-sync, **`train_infer_kl = 0.000042` (`ratio_in_band_frac = 1.0`, `24,576` tokens)** immediately after a `+5e-3` weight perturbation + sync, and `train_infer_kl = 0.000181–0.000228` (`ratio_in_band_frac = 0.99933–0.99966`) across 3 live `32k` RLOO steps (`237,269` active tokens, `85.87–86.39%` prefix cache hit rate).

## 6. Upstream Eviction & Retention Stress Suite (`#4038` / `#3628` / `#4089`)

Non-evicting runs (where KV cache usage stays `< 50%` of the `96k–123k` block pool) do not exercise KV eviction or Mamba slot recycling. To stress the open upstream failure modes tracked in `AI-Hypercomputer/maxtext#6756`, `vllm-project/tpu-inference#4038`, `#3628`, and `#4089`:

```bash
# Offline CPU smoke test:
uv run --extra jax-cpu python benchmarks/bench_prefix_cache_stress.py --dry-run

# Live TPU v6e-8 3-cell isolated ablation (retention_interval=64 vs 0 vs PC=OFF under KV pressure):
python benchmarks/bench_prefix_cache_stress.py \
  --config configs/v6e_qwen35_9b.yaml \
  --layout layout_a \
  --preset quick-exp2 \
  --compare-retention-intervals 64,0 \
  --include-pc-off \
  --out results/pc_stress_ablation.json \
  --markdown-out results/pc_stress_ablation.md
```
