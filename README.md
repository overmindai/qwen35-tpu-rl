# qwen35-tpu-rl

Single-host Google Cloud TPU Trillium (`v6e-8`) utilities, benchmarks, and upstream reproducer notes for **full-weight FP32 multi-turn RL & SFT** on hybrid linear-attention + full-attention models (`Qwen/Qwen3.5-9B`: 24 Gated DeltaNet layers + 8 full-attention layers, `248,320` vocab) using Google's native JAX post-training stack (**MaxText**, **Tunix**, **vLLM / `tpu-inference`**, and **OpenXLA Tokamax**).

- **Research Article:** [Fitting Full-Weight 32k Multi-Turn RL for Hybrid Attention Models on a Single TPU v6e-8](https://overmind.computer/research/single-host-hybrid-rl-v6e)
- **License:** Apache-2.0

---

## Verified Single-Host `v6e-8` Results (`Qwen/Qwen3.5-9B`)

All measurements preserve **pure BF16 rollout weights and KV cache** alongside **full-weight FP32 master weights, FP32 AdamW, and FP32 `lm_head`** (zero LoRA or quantization shortcuts). Usable HBM on `v6e-8` is `31.24 GiB/chip` (`33.55 GB` decimal) = `249.94 GiB` (`268.37 GB` decimal) total.

### 1. Hybrid Mamba/GDN Prefix Caching & Rollout Serving (`Layout A`: `attn_dp=2, model=4`, Pure BF16)

| Workload | Baseline (`PC=OFF`) | Optimized (`PC=ON`, `retention_interval=64`) | Peak HBM / Chip | Key Finding |
|---|---:|---:|---:|---|
| 20-turn rollout (`B=32`, `3.5k → 30.3k`) | `20.14 s`/turn (`31.7k`) | `5.28 → 6.28 s`/turn (`91.98%` hits) | `26.70 GiB` | **`3.21×` faster** 30k turn; flat `O(1)` latency |
| Same-task grouped rollouts (`8 × G=8 = 64`, 6 turns) | — | `7.22–7.39 s` warm (`83.79%` hits) | `29.20 GiB` | `1,717,312 / 2,049,630` tokens cached |
| High-concurrency decode (`B=64 / 96 / 128`) | `2,144 tok/s` (`B=32`) | **`3,142 / 3,893 / 4,808 tok/s`** | `26.70–29.20 GiB` | `0` NaNs; align-mode 8-block Mamba cap at `125` slots (`96` prod cap) |
| Greedy parity (`PC=ON` vs `PC=OFF`, `T=0`) | — | `48/48` exact post-GDN-restore (`1.5e-5` med) | — | Turn 2 (`8.9k`): `64/64` exact (`1.33e-4` med); flush shift `5.177` |

### 2. Full-Weight FP32 Trainer HBM Law (`tp=4, fsdp=2`, `rl.yml` `logical_axis_rules`)

Persistent PJRT buffer residency (`12.66–12.74 GiB/chip`) reflects FP32 master weights + donated FP32 AdamW `mu`/`nu` (`12.51 GiB/chip`) plus sharded inputs; XLA's scoped HLO temporary arena executes transiently inside the remaining `~18.5 GiB/chip` headroom at `<= 65,536` tokens/microbatch and overflows at compile time past the `qkv_proj=device` (`65k`) or `qkv_proj=remat` (`131k`) cliffs.

| Microbatch Tokens | Config | Baseline (`rl.yml`, full head) | Optimized (masked FP32 `lm_head` + `gdn_in_proj_kernel_order` + `qkv_proj`) | PJRT Persistent / XLA Total per Chip | Speedup |
|---:|---|---:|---:|---:|---:|
| `32,768` (`16k × B=2`, `15%` active) | `qkv_proj=device` | `6,771 tok/s`[^b16] | **`10,533 tok/s`** (`3.11 s`) | `12.67 GiB` PJRT (`< 31.24` total) | **`+55.6%`** |
| `32,768` (`8k × B=4`, `3.8%` active SFT) | `qkv_proj=device` | `6,639 tok/s` | **`12,314 tok/s`** (`2.66 s`) *(dense 15% est. `~11.0–11.8k`)* | `12.66 GiB` PJRT (`< 31.24` total) | **`+85.5%`** |
| `65,536` (`32k × B=2`, `15%` active) | `qkv_proj=remat` | `6,771 tok/s` | **`8,662 tok/s`** (`7.57 s`) | `12.73 GiB` PJRT (`< 31.24` total) | **`+27.9%`** |
| `65,536` (`32k×2`, `16k×4`, `8k×8`) | `qkv_proj=device` | — | OOM (`> 31.24 GiB/chip`) | **`38.80–38.83 GiB`** XLA req | Ceiling boundary |
| `131,072` (`32k×4`, `16k×8`) | `qkv_proj=remat` | — | OOM (`> 31.24 GiB/chip`) | **`35.66–35.78 GiB`** XLA req | Ceiling boundary |

[^b16]: `16k × B=2` speedup (`+55.6%`) is conservatively referenced to the `32k × B=2` `rl.yml` full-head baseline (`6,771 tok/s`; `8k × B=2` measured `6,639 tok/s`).

- **Masked FP32 `lm_head` standalone A/B (`32k × B=2`, `15%` active):** `+12.7%` (`6,136 → 6,915 tok/s`), `loss_abs_diff = 9.5e-7`, `grad_norm_rel_diff = 1.42e-4`, `max_abs_lp_diff = 2.18e-3` (~1 BF16 ULP).

### 3. Colocated Rollout + Trainer Lifecycle & Public List Economics (`hbm_utilization=0.78`)

- **Boot / Cycle Peak (vLLM configured for 32k, `16 × 2,048` RLOO update):** `27.75 GiB/chip` (`29.80 GB` decimal) boot; `27.92 GiB/chip` (`29.98 GB` decimal) post-restore cycle (`3.32–3.49 GiB/chip` cushion). Colocated `32k`-sequence post-release FP32 update verified separately at `13.30 GiB/chip` persistent residency (`grad_finite=True`).
- **KV + Weight Release (`release_for_training`):** Unrolling `379` nested scan keys frees **`63.6 GiB`** (`68.3 GB` decimal at `0.78`) to **`81.8 GiB`** (`87.9 GB` decimal at `0.85`).
- **Weight Sync, Drift & Spot Recovery:** **`6.25–6.29 s`** in-memory sync, **`0.000 GB`** HBM drift across steps, `0.020–0.027` post-sync logprob shift, bit-identical (`0.0` max diff) SFT→Orbax→RLOO reload, **`6.71 s`** cold GCS XLA-cache reload.
- **Public Cloud TPU `v6e-8` Unit Economics** (official Google Cloud US list rates: `$10.80/hr` DWS Flex-Start / `$21.60/hr` On-Demand): **`$0.28–$0.35` per 1M** full-weight FP32 training tokens (`$0.57–$0.69` On-Demand), **`~$2.20` per 1k** 6-turn `G=8` grouped rollouts, **`~$11.15` per 1k** 20-turn 30.3k rollouts (`PC=ON`, vs. `~$35+` with `PC=OFF`).

---

## Repository Layout

```text
qwen35-tpu-rl/
├── configs/v6e_qwen35_9b.yaml             # Parameterized pure-BF16 rollout + FP32 trainer profiles
├── scripts/setup_tpu_vm.sh                # Matched 4-repo overlay quintet + tokamax==0.0.19 setup
├── src/qwen35_tpu_rl/
│   ├── masked_lm_head.py                  # @jax.checkpoint masked FP32 lm_head + shard-local vmap + packing
│   ├── maxtext_sharding.py                # rl.yml sharding, GDN qkv_proj remat, nested-scan release_for_training
│   ├── rollout_bridge.py                  # Dual-mode OpenAI HTTP TITO bridge (/v1 + /w/{sid}/v1 + /finalize/{sid})
│   └── schemas.py                         # Fail-closed TITO segment validation, SSE assembly, Arrow Parquet export
├── benchmarks/
│   ├── bench_prefix_cache_parity.py       # Hybrid GDN PC=ON/OFF 20-turn latency, decode sweep, parity & flush check
│   ├── bench_fp32_trainer_hbm.py          # 16k/32k HBM law, masked lm_head grad parity, GDN packing parity
│   └── bench_colocated_lifecycle.py       # 5-step FP32 SFT -> Orbax -> colocated RLOO & 6.25s weight sync
├── reproducers/README.md                  # Structured upstream notes for MaxText, Tunix, tpu-inference, Tokamax
└── tests/                                 # CPU JAX exact grad parity + offline HTTP bridge & config tests
```

---

## Quickstart

### 1. Run CPU Unit Tests Locally (No TPU Needed)

```bash
uv run --extra jax-cpu --extra bridge --extra dev pytest -q
uv run --extra dev ruff check src benchmarks tests
uv run --extra dev mypy src benchmarks tests
```

### 2. Provision, Bootstrap & Convert Weights on a `v6e-8` Host

Provision a single-host `v6e-8` VM on runtime `v2-alpha-tpuv6e` **without** Shielded VM Secure Boot (Secure Boot enables Linux integrity lockdown and blocks `vbar_control_agent` PCI BAR `mmap` with `EPERM`). Then bootstrap the matched overlay container:

```bash
export TPU_XLA_CACHE_URI="gs://<your-regional-bucket>/xla-cache/v6e-qwen35-9b"
./scripts/setup_tpu_vm.sh
```

Stage `Qwen/Qwen3.5-9B` Hugging Face weights (`c202236235762e1c871ad0ccb60c8ee5ba337b9a`) and convert once to a scanned MaxText Orbax checkpoint inside the container (optionally copy to regional GCS for `4–9 s` future reloads):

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

Run any benchmark inside the container:

```bash
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_prefix_cache_parity.py --mode stress --batch-sizes 64,96,128
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_prefix_cache_parity.py --mode parity
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_prefix_cache_parity.py --mode flush
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_fp32_trainer_hbm.py --mode parity-32k
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_fp32_trainer_hbm.py --mode train --seq-len 32768 --batch-size 2 --qkv-remat remat
docker exec qwen35-tpu-rl python3 /workspace/qwen35-tpu-rl/benchmarks/bench_colocated_lifecycle.py --rl-seq-len 2048 --rl-batch-size 16
```

---

## Citation

```bibtex
@misc{joshi2026fitting,
  author = {Joshi, Aditya},
  title = {Fitting Full-Weight 32k Multi-Turn RL for Hybrid Attention Models on a Single TPU v6e-8},
  year = {2026},
  howpublished = {Overmind},
  url = {https://overmind.computer/research/single-host-hybrid-rl-v6e}
}
```
