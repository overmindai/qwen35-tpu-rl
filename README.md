# qwen35-tpu-rl

[![CI](https://github.com/overmindai/qwen35-tpu-rl/actions/workflows/ci.yml/badge.svg)](https://github.com/overmindai/qwen35-tpu-rl/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

Single-host Google Cloud TPU Trillium (`v6e-8`, `31.24 GiB/chip` usable HBM) systems utilities, benchmarks, prefix-caching stress probes, dual-mode OpenAI HTTP TITO bridge, and sanitized scalar telemetry for **full-parameter FP32 on-policy RL** and **hybrid-attention BF16 serving** of `Qwen/Qwen3.5-9B` (24 Gated DeltaNet layers + 8 full-attention layers, `248,320` vocab) on **MaxText**, **Tunix**, **vLLM / `tpu-inference`**, and **OpenXLA Tokamax**.

- **Run Telemetry:** [results/](results/README.md) (exact sanitized scalar JSON records from our `v6e-8` runs)
- **Reproduction & Controls Guide:** [reproducers/README.md](reproducers/README.md)
- **License:** [Apache-2.0](LICENSE)

---

## Highlights — What Fits on a Single TPU `v6e-8` (`Qwen/Qwen3.5-9B`)

On one 8-chip Trillium host (`256 GB` nominal / `31.24 GiB/chip` usable HBM), the trainer runs **full-parameter FP32 master weights, FP32 AdamW moments, and an FP32 masked output head** (`tp=4, fsdp=2`, `rl.yml`) while serving runs **pure BF16 weights and KV cache** (`attn_dp=2, model=4`) with hybrid Mamba/GDN prefix caching enabled (`PC=ON`). All measurements below come directly from [results/colocated_32k_rloo_metrics.json](results/colocated_32k_rloo_metrics.json), [results/stage_a_v2_metrics.json](results/stage_a_v2_metrics.json), and [results/overnight_v6e_metrics.json](results/overnight_v6e_metrics.json).

### 1. Live Colocated `32k` FP32 RLOO + Host-RAM `OptState` Offload (`results/colocated_32k_rloo_metrics.json`)

- **FP32 AdamW `OptState` host-RAM offload (`offload_optimizer_state_to_host` / `restore_optimizer_state_from_host`) + `remat_policy="full"`:**
  - MaxText's default `rl.yml` (`decoder_layer_input="offload"`) triggers an XLA post-optimization internal compiler error (`Bitcast cannot have different memory spaces of output (5) and operand (0)`) on scanned Qwen3.5 GDN blocks (`bf16[8,3,1,8192,1024]`).
  - Moving FP32 AdamW `mu`/`nu` states to host RAM between optimizer updates reclaims **`8.32 GiB/chip`** (`66.56 GiB` host-wide) with **bit-exact FP32 optimizer math**, cutting standalone `2 × 32,768` (`active_cap=6,144`) peak HBM to **`16.89 GiB/chip`** (`4.28 GiB/chip` steady) and colocated `2 × 32,768` peak HBM to **`29.34 GiB/chip`** (`19.24 GiB/chip` steady after KV restore).
- **Pre-sync & post-sync `+5e-3` weight-perturbation `PC=ON` FP32 oracle certification (`MaxTextForCausalLM` on `tpu-inference@56fa4c60`):**
  - **Pre-sync** (`32` concurrent 2-turn rollouts, `5,207` active tokens): **`train_infer_kl = 0.000173`**, **`ratio_in_band_frac = 0.999808`** (`[0.80, 1.28]`), `max_abs_log_ratio = 0.2233`.
  - **Post-sync `+5e-3` perturbation** (`16` rollouts, `24,576` active tokens): **`train_infer_kl = 0.000042`**, **`ratio_in_band_frac = 1.0` (`100%`)**, `max_abs_log_ratio = 0.0383`, `weight_sync_s = 23.19 s` (cold).
- **3 live colocated `32k` FP32 RLOO steps (`192/192` multi-turn agent trajectories, `G=8 × 8` tasks/step, `PC=ON`, `static_max_active_tokens = 6k / 12k / 16k`):**

| Step | Scorable | Active Tokens | Prefix Cache Hit | `train_infer_kl` | `ratio_in_band` | `post_update_kl` | `grad_norm` | `rollout / train / sync` |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1** (cold) | `64/64` (`100%`) | `35,949` | `86.39%` | `0.000228` | `99.93%` | `0.01694` | `0.1993` | `805.9 s / 196.5 s / 21.5 s` |
| **2** (warm) | `64/64` (`100%`) | `88,327` | `85.87%` | `0.000181` | `99.96%` | `0.01241` | `0.0919` | `555.5 s / 187.9 s / 6.36 s` |
| **3** (warm + ckpt) | `64/64` (`100%`) | `112,993` | `85.94%` | `0.000210` | `99.97%` | `0.01854` | `0.1411` | `536.5 s / 169.4 s / 6.35 s` |

Across all `237,269` trained tokens: `0` NaNs, `0` active-cap drops, `0` truncated rows, `100%` TITO prefix hit rate, `19.24 GiB/chip` steady HBM across every KV restore, and an atomic FP32 Orbax OCDBT checkpoint committed on Step 3.

### 2. Steady-State Serving Throughput & Event-Loop Diagnosis (`results/colocated_32k_rloo_metrics.json`)

- **`layout_a_serving` (`attn_dp=2, model=4`, `max_num_seqs=96`, `hbm_util=0.85`, `concurrency=64`):**
  - Booted in `101.5 s` (`123,024` attention blocks = `1.97M` KV tokens, `962` compact Mamba blocks, `26.67 GiB/chip` in-use / `28.27 GiB/chip` peak).
  - Reached **`3,215.1 tok/s`** steady-state generation (`94.96%` prefix cache hit rate) with **`0.315 ms` p50 / `7.741 ms` p95** Python asyncio event-loop lag — ruling out Python GIL / HTTP bridge contention on the TPU host.
- **`layout_a0` (`TP=8`, `attn_dp=1`, `max_num_seqs=96`, `hbm_util=0.85` KV profile):** `75,662` attention blocks (`2,407,080` KV tokens = `73.5×` `32k` concurrency) and `585` Mamba blocks at `26.56 GiB/chip`.

### 3. Projection Rematerialization Grid (`tp=4, fsdp=2`, `rl.yml`, 15% active targets)

Holding sequence length and batch fixed at `2 × 32,768` (`65,536` positions), saving projection activations failed XLA compilation (`38.83 GiB` HLO temporaries > `31.24 GiB`), whereas recomputing them ran at **8,662 processed positions/s** (`7.566 s/step`). `bench_fp32_trainer_hbm.py` also accepts `--attn-proj-remat` independently of `--qkv-remat` for a 2×2 ablation.

| Rows × sequence length | Positions per update | Save on device | Recompute |
|---|---:|---:|---:|
| `2 × 16,384` | `32,768` | `10,533 pos/s` (`3.111 s`) | — |
| `8 × 8,192` | `65,536` | OOM (`38.80 GiB` HLO) | — |
| `4 × 16,384` | `65,536` | OOM (`38.80 GiB` HLO) | — |
| `2 × 32,768` | `65,536` | OOM (`38.83 GiB` HLO) | `8,662 pos/s` (`7.566 s`) |
| `8 × 16,384` | `131,072` | — | OOM (`35.66 GiB` HLO) |
| `4 × 32,768` | `131,072` | — | OOM (`35.78 GiB` HLO) |

*`—` indicates untested cells. Separately, a 5-step `4 × 8,192` SFT warmup (`308` active targets/row) ran at `12,314 pos/s` (`2.661 s/step`).*

### 4. Upstream Findings, Controls & Remaining Open Checks

| Probe / Finding | Verified Observation (`results/*.json`) | Root Cause / Open Control |
|---|---|---|
| **XLA `S(5)` activation-offload ICE** | `decoder_layer_input="offload"` (MaxText default `rl.yml`) crashes XLA post-optimization on scanned Qwen3.5 GDN blocks (`bf16[8,3,1,8192,1024]`). | Worked around cleanly via `remat_policy="full"` + FP32 `OptState` host-RAM offload (`16.89 GiB/chip` standalone / `29.34 GiB/chip` colocated `2×32k`). |
| **GDN sequence packing (`64`-tok control)** | Passing multi-segment `decoder_segment_ids` with `packing=False` matched `0.0` on segment `A` and leaked **`3.54398` nats** on segment `B` (`packing_safe_for_gdn: false`). | Root-caused to MaxText `src/maxtext/models/qwen3.py:1495`, which drops `decoder_segment_ids` in `MODEL_MODE_TRAIN` whenever `cfg.packing=False` (even though `attentions.py` honors them and `tokamax_gdn.py:162` accepts `segment_ids` when `packing=True`). Keep 1-seq-per-row until re-tested with `packing=True`. |
| **Hybrid prefix caching (`PC=ON`, `56fa4c60`)** | Clean in the non-evicting regime: `267k+` FP32-scored tokens across pre-sync (`1.7e-4` KL), post-sync `+5e-3` (`4.2e-5` KL, `100%` in band), and 3 live `32k` RLOO steps (`1.8e-4–2.3e-4` KL, `86%` hits). | Non-evicting runs do *not* exercise KV eviction (`tpu-inference#4038` / `maxtext#6756`) or interior Mamba resume under `prefix_cache_retention_interval > 0` (`tpu-inference#3628`). Use `benchmarks/bench_prefix_cache_stress.py` to test those regimes explicitly. |
| **Masked FP32 `lm_head` (`32k × 2`)** | `6,136 → 6,915 pos/s` fwd+bwd (`+12.7%`, chunks `4,096 → 1,024`). Loss diff `9.5e-7` (`< 1e-5`); CPU FP32 unit tests exact (`< 1e-5`). | Live TPU `max_abs_lp_diff = 0.00218` and `grad_norm_rel_diff = 1.42e-4` missed `1e-4` under mismatched chunks (`4,096` vs `1,024`). Re-run with `--full-chunk-size 1024`. |

At Google Cloud's published `us-east1` list rates (`$1.35/chip-hr` = **`$10.80/hr`** Flex-start; `$2.70/chip-hr` = **`$21.60/hr`** On-demand; compute only):
- **`2 × 16k` training (`10,533 pos/s`):** **`$0.28`** Flex / `$0.57` On-demand per `1M` processed positions.
- **`2 × 32k` training (`8,662 pos/s`):** **`$0.35`** Flex / `$0.69` On-demand per `1M` processed positions (**`$2.31` / `1M` active targets** at `15%` mask density).
- **6-turn grouped (`8 × G=8 = 64`, `83.79%` hits):** **`$3.02`** Flex (`$6.03` On-demand) per `1,000` conversations (`64.324 s` incl. compile); **`$2.19`** Flex warm (`46.792 s`).
- **20-turn (`B=32`, `3.5k → 30.3k`, `91.98%` hits):** **`$14.31`** Flex (`$28.61` On-demand) per `1,000` conversations (`152.599 s`); **`$11.15`** Flex warm (`118.889 s`).

---

## Repository Layout

```text
qwen35-tpu-rl/
├── .github/workflows/ci.yml               # CPU CI: ruff, mypy, pytest, dry-run stress check
├── configs/v6e_qwen35_9b.yaml             # Parameterized pure-BF16 rollout + FP32 trainer profiles
├── results/                               # Sanitized exact scalar JSON telemetry from v6e-8 runs
├── scripts/setup_tpu_vm.sh                # Matched 4-repo overlay quintet + tokamax==0.0.19 setup
├── src/qwen35_tpu_rl/
│   ├── masked_lm_head.py                  # Masked FP32 lm_head, OptState host offload, packing, Orbax
│   ├── maxtext_sharding.py                # rl.yml sharding, release key diagnostics, vLLM kwargs overrides
│   ├── prefix_cache_stress.py             # Fail-closed FP32 oracle & #4038/#3628/#4089/post-sync probes
│   ├── rollout_bridge.py                  # Dual-mode OpenAI HTTP TITO bridge (/v1 + /w/{sid}/v1 + /finalize/{sid})
│   └── schemas.py                         # Fail-closed TITO segment validation, SSE assembly, Parquet export
├── benchmarks/
│   ├── bench_prefix_cache_parity.py       # Decode timings, greedy parity (first_mismatch_pos), weight sensitivity
│   ├── bench_prefix_cache_stress.py       # #4038/#3628/#4089/post-sync stress suite + retention 64 vs 0 ablation
│   ├── bench_fp32_trainer_hbm.py          # 2x2 projection sweep, matched-chunk masked head check, GDN packing
│   └── bench_colocated_lifecycle.py       # SFT warmup, Orbax reload, OptState host offload, colocated RLOO
├── reproducers/README.md                  # Structured upstream notes & follow-up controls
└── tests/                                 # CPU JAX exact grad & offload parity, stress probes, HTTP bridge tests
```

---

## Quickstart

### 1. Run CPU Unit Tests & Offline Stress Smoke Test (No TPU Needed)

```bash
uv run --extra jax-cpu --extra bridge --extra dev pytest -q
uv run --extra dev ruff check src benchmarks tests
uv run --extra dev mypy src benchmarks tests
uv run --extra jax-cpu python benchmarks/bench_prefix_cache_stress.py --dry-run
```

### 2. Provision, Bootstrap & Convert Weights on a `v6e-8` Host

Provision a dedicated `v6e-8` VM on `v2-alpha-tpuv6e` (see [reproducers/README.md](reproducers/README.md#host-and-runtime) for the Shielded Secure Boot `EPERM` note):

```bash
export TPU_XLA_CACHE_URI="gs://<your-regional-bucket>/xla-cache/v6e-qwen35-9b"
./scripts/setup_tpu_vm.sh
```

Stage `Qwen/Qwen3.5-9B` Hugging Face weights (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`) and convert once to a scanned MaxText Orbax checkpoint inside the container:

```bash
docker exec qwen35-tpu-rl bash -lc '
  huggingface-cli download Qwen/Qwen3.5-9B \
    --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
    --local-dir /dev/shm/qwen3.5-9b-hf
  python3 -m maxtext.checkpoint_conversion.to_maxtext \
    /opt/maxtext-overlay/src/maxtext/configs/base.yml \
    model_name=qwen3.5-9b \
    hf_access_token="" \
    base_output_directory=/dev/shm/qwen3.5-9b-orbax \
    scan_layers=true \
    use_multimodal=false \
    hf_model_path=/dev/shm/qwen3.5-9b-hf
'
```

Run the single-host benchmarks & controls:

```bash
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_prefix_cache_parity.py --mode stress --layout layout_a_serving --batch-sizes 64,96
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_prefix_cache_stress.py --preset quick-exp2 --compare-retention-intervals 64,0 --include-pc-off
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_fp32_trainer_hbm.py --mode parity-32k --full-chunk-size 1024 --masked-chunk-size 1024
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 --attn-proj-remat device --qkv-remat remat
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_fp32_trainer_hbm.py --mode gdn-packing --control substitute-a --seg-a-len 6101 --seg-b-len 6144
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_colocated_lifecycle.py --rl-seq-len 2048 --rl-batch-size 16 --offload-opt-state --full-tree-check --require-exact-release-keys
```

---

## Citation

```bibtex
@misc{joshi2026qwen35tpurL,
  author       = {Joshi, Aditya},
  title        = {{qwen35-tpu-rl: Full-Parameter FP32 Colocated Hybrid-Attention RL on Single-Host TPU v6e-8}},
  year         = {2026},
  month        = dec,
  howpublished = {GitHub},
  url          = {https://github.com/overmindai/qwen35-tpu-rl}
}
```
