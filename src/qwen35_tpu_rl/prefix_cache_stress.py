"""Hybrid GDN/attention prefix-caching stress probes and fail-closed FP32 trainer oracle scoring.

Targets four distinct failure surfaces on MaxTextForCausalLM + tpu-inference@56fa4c60:
  1. `tpu-inference#4038` / `maxtext#6756`: Same-step prefix hits under KV cache pressure and
     system-prompt switching (RPA v3 per-sequence write/read race).
  2. `tpu-inference#3628`: Unwritten GDN checkpoint resume on interior boundaries under
     `prefix_cache_retention_interval > 0` (e.g. 64 vs 0) after Mamba slot pool churn.
  3. `tpu-inference#4089`: Concurrent unique-prefix long decodes (0% cache hit) cross-corrupting
     mid-decode requests.
  4. Post-weight-sync cache invalidation: scoring post-`update_params` cached rollouts directly
     against the uncached FP32 trainer at the perturbed weights `W1`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import random
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

# Parity constants matching single-host RL trainer/sampler gates.
KL_K3_CLIP_MIN = -10.0
KL_K3_CLIP_MAX = 5.0
LOG_RATIO_CLIP = 20.0
RATIO_BAND_LOW = 0.80
RATIO_BAND_HIGH = 1.28
DEFAULT_MIN_RATIO_IN_BAND = 0.99
DEFAULT_MAX_TRAIN_INFER_KL = 1e-2

# Matches tpu-inference#4038 lost-user-turn symptom patterns.
LOST_INPUT_RE = re.compile(
    r"^(//|thought\b)|\b(no input|apologi[sz]e|glitch|the prompt|input was empty|provide the|missing input)\b",
    re.IGNORECASE,
)

# Detects degenerate repeated single-character gibberish (e.g. '!!!!!!!!' in tpu-inference#3628).
DEGENERATE_REPEAT_RE = re.compile(r"(.)\1{15,}")

_4038_RULES = " ".join(
    f"Rule {i}: keep the exact record tag, preserve meaning, transliterate proper names, and translate labels."
    for i in range(1, 14)
)
_4038_NOUN = {"address": "postal address", "name": "organization name"}
_4038_PAIRS: tuple[tuple[tuple[str, bool], tuple[str, bool]], ...] = (
    (("address", False), ("address", True)),
    (("address", False), ("name", False)),
    (("name", False), ("name", True)),
    (("name", True), ("name", False)),
    (("address", True), ("address", False)),
    (("name", True), ("address", False)),
)


@dataclasses.dataclass(frozen=True)
class RolloutRecord:
    """Single rollout trajectory captured from vLLM-TPU for semantic + FP32 oracle evaluation."""

    probe_id: str
    prompt_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    sampler_logprobs: tuple[float, ...]
    output_text: str
    finish_reason: str = "stop"
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class PromptSwitchCase:
    """One synthetic request in the #4038 alternating-segment prompt-switch workload."""

    case_id: str
    block_idx: int
    pos_in_block: int
    kind: str
    cyrillic: bool
    system_prompt: str
    user_prompt: str
    expected_marker: str
    is_post_switch_window: bool


@dataclasses.dataclass(frozen=True)
class InteriorResumeCase:
    """One truncated-prefix resume request for the #3628 unwritten-GDN-checkpoint probe."""

    case_id: str
    prefix_len: int
    block_idx: int
    is_chunk_boundary: bool
    is_retention_multiple_64: bool
    needle: str
    prompt_ids: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class UniquePrefixCase:
    """One unique-prefix counting request faithfully mirroring tpu-inference#4089."""

    case_id: str
    round_idx: int
    req_idx: int
    marker_word: str
    count_max: int
    user_prompt: str


def _clean_float(val: float) -> float | None:
    return round(float(val), 6) if math.isfinite(val) else None


def compute_parity_metrics(
    records: Sequence[RolloutRecord],
    trainer_logprobs_by_record: Sequence[Sequence[float]],
    *,
    min_ratio_in_band: float = DEFAULT_MIN_RATIO_IN_BAND,
    max_train_infer_kl: float = DEFAULT_MAX_TRAIN_INFER_KL,
    ratio_band_low: float = RATIO_BAND_LOW,
    ratio_band_high: float = RATIO_BAND_HIGH,
    top_k_worst: int = 5,
) -> dict[str, Any]:
    """Fail-closed sampler-vs-FP32-trainer logprob parity metrics.

    Every non-finite sampler or trainer logprob fails closed: `num_nonfinite > 0` forces
    `passed = False`, `ratio_in_band_frac = 0.0`, and counts the sequence as out-of-band.
    """
    if len(records) != len(trainer_logprobs_by_record):
        raise ValueError(
            f"Record count ({len(records)}) != trainer logprob count ({len(trainer_logprobs_by_record)})"
        )

    active_tokens = 0
    num_nonfinite = 0
    num_sequences_with_nonfinite = 0
    kl_k3_sum = 0.0
    kl_k1_sum = 0.0
    in_band_count = 0
    seq_tis_oob_099_101 = 0
    seq_tis_oob_0999_1002 = 0
    all_abs_deltas: list[float] = []
    per_seq_diags: list[dict[str, Any]] = []

    for rec, tr_lps in zip(records, trainer_logprobs_by_record, strict=True):
        n = min(len(rec.output_ids), len(rec.sampler_logprobs), len(tr_lps))
        if n == 0:
            continue

        seq_nonfinite = 0
        seq_deltas: list[float] = []
        seq_k3 = 0.0
        seq_in_band = 0
        for idx in range(n):
            lp_samp = float(rec.sampler_logprobs[idx])
            lp_train = float(tr_lps[idx])
            active_tokens += 1
            if not (math.isfinite(lp_samp) and math.isfinite(lp_train)):
                num_nonfinite += 1
                seq_nonfinite += 1
                continue
            # delta = logp_trainer - logp_sampler (exact sign convention of Schulman k3 / RLOO IS ratio)
            delta = lp_train - lp_samp
            lr_c = max(KL_K3_CLIP_MIN, min(KL_K3_CLIP_MAX, delta))
            k3_tok = max(0.0, (math.exp(lr_c) - 1.0) - lr_c)
            ratio = math.exp(max(-LOG_RATIO_CLIP, min(LOG_RATIO_CLIP, delta)))
            kl_k3_sum += k3_tok
            kl_k1_sum += lp_samp - lp_train
            seq_k3 += k3_tok
            abs_d = abs(delta)
            all_abs_deltas.append(abs_d)
            seq_deltas.append(delta)
            if ratio_band_low <= ratio <= ratio_band_high:
                in_band_count += 1
                seq_in_band += 1

        if seq_nonfinite > 0:
            num_sequences_with_nonfinite += 1
            seq_tis_oob_099_101 += 1
            seq_tis_oob_0999_1002 += 1
            seq_geo_ratio = float("nan")
            seq_max_abs = float("inf")
            seq_mean_k3 = float("nan")
        else:
            mean_delta = sum(seq_deltas) / len(seq_deltas)
            seq_geo_ratio = math.exp(max(-LOG_RATIO_CLIP, min(LOG_RATIO_CLIP, mean_delta)))
            if not (0.99 <= seq_geo_ratio <= 1.01):
                seq_tis_oob_099_101 += 1
            if not (0.999 <= seq_geo_ratio <= 1.002):
                seq_tis_oob_0999_1002 += 1
            seq_max_abs = max(abs(d) for d in seq_deltas)
            seq_mean_k3 = seq_k3 / len(seq_deltas)

        per_seq_diags.append(
            {
                "probe_id": rec.probe_id,
                "prompt_len": len(rec.prompt_ids),
                "output_len": n,
                "seq_nonfinite": seq_nonfinite,
                "seq_train_infer_kl": _clean_float(seq_mean_k3),
                "seq_max_abs_lp_diff": _clean_float(seq_max_abs),
                "seq_geo_is_ratio": _clean_float(seq_geo_ratio),
                "seq_ratio_in_band_frac": round(seq_in_band / n, 6) if seq_nonfinite == 0 else 0.0,
                "metadata": dict(rec.metadata),
                "output_preview": rec.output_text[:100],
            }
        )

    all_finite = num_nonfinite == 0
    num_scored_seqs = len(per_seq_diags)
    if not all_finite or active_tokens == 0:
        train_infer_kl = float("nan")
        kl_k1 = float("nan")
        ratio_in_band_frac = 0.0
        med_abs = float("nan")
        p99_abs = float("nan")
        p999_abs = float("nan")
        max_abs = float("nan")
    else:
        arr = np.asarray(all_abs_deltas, dtype=np.float64)
        train_infer_kl = kl_k3_sum / active_tokens
        kl_k1 = kl_k1_sum / active_tokens
        ratio_in_band_frac = in_band_count / active_tokens
        med_abs = float(np.median(arr))
        p99_abs = float(np.percentile(arr, 99))
        p999_abs = float(np.percentile(arr, 99.9))
        max_abs = float(np.max(arr))

    passed = bool(
        all_finite
        and active_tokens > 0
        and math.isfinite(train_infer_kl)
        and train_infer_kl < max_train_infer_kl
        and ratio_in_band_frac >= min_ratio_in_band
    )

    worst = sorted(
        per_seq_diags,
        key=lambda d: (
            d["seq_nonfinite"] > 0,
            float("inf") if d["seq_max_abs_lp_diff"] is None else float(d["seq_max_abs_lp_diff"]),
        ),
        reverse=True,
    )[:top_k_worst]

    return {
        "passed": passed,
        "num_sequences": num_scored_seqs,
        "active_tokens": active_tokens,
        "num_nonfinite": num_nonfinite,
        "num_sequences_with_nonfinite": num_sequences_with_nonfinite,
        "train_infer_kl": _clean_float(train_infer_kl),
        "kl_k1": _clean_float(kl_k1),
        "ratio_in_band_frac": round(ratio_in_band_frac, 6),
        "med_abs_lp_diff": _clean_float(med_abs),
        "p99_abs_lp_diff": _clean_float(p99_abs),
        "p999_abs_lp_diff": _clean_float(p999_abs),
        "max_abs_lp_diff": _clean_float(max_abs),
        "seq_tis_oob_099_101": seq_tis_oob_099_101,
        "seq_tis_oob_0999_1002": seq_tis_oob_0999_1002,
        "thresholds": {
            "min_ratio_in_band_frac": min_ratio_in_band,
            "max_train_infer_kl": max_train_infer_kl,
            "token_ratio_band": [ratio_band_low, ratio_band_high],
        },
        "worst_sequences": worst,
    }


def score_records_with_fp32_oracle(
    actor_model: Any,
    records: Sequence[RolloutRecord],
    *,
    mesh: Any | None = None,
    bucket_len: int = 8192,
    batch_size: int = 2,
    chunk_size: int = 512,
    pad_id: int = 248044,
    max_active_per_row: int | None = None,
    min_ratio_in_band: float = DEFAULT_MIN_RATIO_IN_BAND,
    max_train_infer_kl: float = DEFAULT_MAX_TRAIN_INFER_KL,
) -> dict[str, Any]:
    """Score captured rollout records against an uncached FP32 MaxText teacher-forced forward pass.

    Places one sequence per row in static `[batch_size, bucket_len]` buckets (eliminating any
    cross-document GDN packing confounder) and computes exact FP32 next-token logprobs over only
    the generated `output_ids` positions via `masked_fp32_sequence_logprobs`.
    """
    import jax
    import jax.numpy as jnp

    from qwen35_tpu_rl.masked_lm_head import masked_fp32_sequence_logprobs

    if bucket_len < 4:
        raise ValueError(f"bucket_len must be >= 4, got {bucket_len}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    scorable: list[RolloutRecord] = []
    skipped_over_bucket: list[dict[str, Any]] = []
    max_out_len = 0
    for rec in records:
        n_out = min(len(rec.output_ids), len(rec.sampler_logprobs))
        total_len = len(rec.prompt_ids) + n_out
        if n_out == 0 or len(rec.prompt_ids) == 0:
            continue
        if total_len > bucket_len:
            skipped_over_bucket.append(
                {"probe_id": rec.probe_id, "total_len": total_len, "bucket_len": bucket_len}
            )
            continue
        scorable.append(rec)
        max_out_len = max(max_out_len, n_out)

    if not scorable:
        empty_metrics = compute_parity_metrics(
            [], [], min_ratio_in_band=min_ratio_in_band, max_train_infer_kl=max_train_infer_kl
        )
        return {
            "metrics": empty_metrics,
            "bucket_len": bucket_len,
            "batch_size": batch_size,
            "overflow_tokens": 0,
            "skipped_over_bucket": skipped_over_bucket,
            "trainer_logprobs_by_id": {},
        }

    eff_chunk = min(int(chunk_size), max(1, bucket_len - 1))
    raw_active_cap = max_active_per_row if max_active_per_row is not None else max_out_len
    eff_active_cap = min(bucket_len - 1, ((max(1, int(raw_active_cap)) + eff_chunk - 1) // eff_chunk) * eff_chunk)

    use_nnx_jit = False
    nnx_mod: Any = None
    try:
        from flax import nnx as _nnx

        if isinstance(actor_model, _nnx.Module):
            use_nnx_jit = True
            nnx_mod = _nnx
    except ImportError:
        pass

    def _forward_impl(
        mod: Any, tok_ids: jax.Array, pos_ids: jax.Array, seg_ids: jax.Array, loss_mask: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        return masked_fp32_sequence_logprobs(
            mod,
            tok_ids,
            loss_mask,
            max_active_per_row=eff_active_cap,
            chunk_size=eff_chunk,
            positions=pos_ids,
            decoder_segment_ids=seg_ids,
            pad_id=pad_id,
        )

    eval_fn: Any = nnx_mod.jit(_forward_impl) if use_nnx_jit else _forward_impl

    trainer_lps: list[list[float]] = []
    trainer_lps_by_id: dict[str, list[float]] = {}
    total_overflow = 0

    ctx = mesh if mesh is not None else contextlib.nullcontext()
    with ctx:
        for start in range(0, len(scorable), batch_size):
            batch_recs = scorable[start : start + batch_size]
            tok_np = np.full((batch_size, bucket_len), pad_id, dtype=np.int32)
            pos_np = np.zeros((batch_size, bucket_len), dtype=np.int32)
            seg_np = np.zeros((batch_size, bucket_len), dtype=np.int32)
            mask_np = np.zeros((batch_size, bucket_len - 1), dtype=np.float32)

            spans: list[tuple[int, int, str]] = []
            for row_i, rec in enumerate(batch_recs):
                n_out = min(len(rec.output_ids), len(rec.sampler_logprobs))
                full_ids = list(rec.prompt_ids) + list(rec.output_ids[:n_out])
                n_tot = len(full_ids)
                tok_np[row_i, :n_tot] = np.asarray(full_ids, dtype=np.int32)
                pos_np[row_i, :n_tot] = np.arange(n_tot, dtype=np.int32)
                seg_np[row_i, :n_tot] = 1
                # Next-token prediction at position p predicts token p+1.
                # output_ids[0] lives at index len(prompt_ids), predicted from index len(prompt_ids)-1.
                out_start = len(rec.prompt_ids) - 1
                out_end = out_start + n_out
                mask_np[row_i, out_start:out_end] = 1.0
                spans.append((out_start, out_end, rec.probe_id))

            lp_full, ovf = eval_fn(
                actor_model,
                jnp.asarray(tok_np),
                jnp.asarray(pos_np),
                jnp.asarray(seg_np),
                jnp.asarray(mask_np),
            )
            total_overflow += int(ovf)
            lp_np = np.asarray(lp_full, dtype=np.float64)
            for row_i, (out_start, out_end, probe_id) in enumerate(spans):
                seq_lps = [float(x) for x in lp_np[row_i, out_start:out_end]]
                trainer_lps.append(seq_lps)
                trainer_lps_by_id[probe_id] = seq_lps

    metrics = compute_parity_metrics(
        scorable,
        trainer_lps,
        min_ratio_in_band=min_ratio_in_band,
        max_train_infer_kl=max_train_infer_kl,
    )
    if total_overflow > 0:
        metrics["passed"] = False

    return {
        "metrics": metrics,
        "bucket_len": bucket_len,
        "batch_size": batch_size,
        "active_cap": eff_active_cap,
        "overflow_tokens": total_overflow,
        "skipped_over_bucket": skipped_over_bucket,
        "trainer_logprobs_by_id": trainer_lps_by_id,
    }


# ---------------------------------------------------------------------------
# Probe 1: tpu-inference#4038 / maxtext#6756 — Prompt-switch under KV pressure
# ---------------------------------------------------------------------------


def _4038_system_prompt(kind: str, cyrillic: bool, repeat_factor: int = 1) -> str:
    tail = (
        " Cyrillic names follow the national transliteration standard and keep the short legal form."
        if cyrillic
        else ""
    )
    rules = " ".join([_4038_RULES] * max(1, int(repeat_factor)))
    return (
        f"You render each input into English for a structured database. Each input is a single {_4038_NOUN[kind]} "
        f"prefixed by a record tag like [REC-0001]. {rules}{tail} "
        "Start your reply with the exact record tag [REC-xxxx], then the English rendering only."
    )


def build_4038_prompt_switch_workload(
    *,
    seed: int = 7,
    segments: int = 6,
    long_block: int = 64,
    short_block: int = 16,
    prefix_repeat: int = 2,
    post_switch_window: int = 16,
) -> list[PromptSwitchCase]:
    """Build alternating LONG/SHORT prompt-switch segments modeled directly on tpu-inference#4038."""
    rng = random.Random(seed)
    pick = rng.choice
    corpus: dict[tuple[str, bool], list[Any]] = {
        ("address", False): [
            lambda: (
                f"{pick(['شارع الملك فهد', 'شارع الجامعة', 'شارع الحسين'])} "
                f"{rng.randint(1, 300)}، {pick(['عمان', 'الرياض', 'دبي'])}"
            ),
            lambda: (
                f"{pick(['北京市', '上海市', '深圳市'])}{pick(['朝阳区', '浦东新区', '南山区'])}"
                f"{pick(['建国路', '世纪大道', '科技园路'])}{rng.randint(1, 200)}号"
            ),
            lambda: (
                f"{pick(['Λεωφ. Κηφισίας', 'Οδός Ερμού', 'Οδός Αθηνάς'])} "
                f"{rng.randint(1, 200)}, {pick(['Αθήνα', 'Θεσσαλονίκη'])} {rng.randint(10000, 99999)}"
            ),
        ],
        ("address", True): [
            lambda: (
                f"ул. {pick(['Витоша', 'Оборище', 'Раковски'])} "
                f"№{rng.randint(1, 120)}, {pick(['София', 'Пловдив'])}, BG"
            ),
            lambda: (
                f"{rng.randint(100000, 699999)}, г. {pick(['Москва', 'Казань', 'Самара'])}, "
                f"ул. {pick(['Ленина', 'Тверская', 'Мира'])}, д. {rng.randint(1, 90)}"
            ),
        ],
        ("name", False): [
            lambda: f"شركة {pick(['النور', 'الأمل', 'الفجر'])} {pick(['للتجارة', 'للمقاولات', 'للاستثمار'])} ذ.م.م",
            lambda: (
                f"{pick(['北京', '上海', '深圳'])}{pick(['华兴', '长城', '东方'])}"
                f"{pick(['科技', '贸易', '物流'])}有限公司"
            ),
            lambda: f"{pick(['ΑΛΦΑ', 'ΔΕΛΤΑ', 'ΟΡΙΖΩΝ'])} {pick(['ΤΕΧΝΙΚΗ', 'ΕΜΠΟΡΙΚΗ'])} Α.Ε.",
        ],
        ("name", True): [
            lambda: f'ООО "{pick(["Ромашка", "Восток", "Сибирь"])} {pick(["Трейд", "Строй", "Логистик"])}"',
            lambda: f'"{pick(["Витоша", "Балкан", "Тракия"])} {pick(["Инвест", "Трейд", "Консулт"])}" ЕООД',
        ],
    }

    cases: list[PromptSwitchCase] = []
    req_counter = 0
    for seg in range(segments):
        pair = _4038_PAIRS[seg % len(_4038_PAIRS)]
        for sub_idx, (key, size) in enumerate(zip(pair, (long_block, short_block), strict=True)):
            block_idx = 2 * seg + sub_idx
            sys_p = _4038_system_prompt(key[0], key[1], repeat_factor=prefix_repeat)
            for pos in range(size):
                marker = f"REC-{req_counter:04d}"
                user_text = f"[{marker}] {pick(corpus[key])()}"
                cases.append(
                    PromptSwitchCase(
                        case_id=f"p4038_b{block_idx:02d}_p{pos:03d}",
                        block_idx=block_idx,
                        pos_in_block=pos,
                        kind=key[0],
                        cyrillic=key[1],
                        system_prompt=sys_p,
                        user_prompt=user_text,
                        expected_marker=marker,
                        is_post_switch_window=(block_idx > 0 and pos < post_switch_window),
                    )
                )
                req_counter += 1
    return cases


def evaluate_4038_outputs(
    cases: Sequence[PromptSwitchCase],
    records: Sequence[RolloutRecord],
) -> dict[str, Any]:
    """Evaluate #4038 prompt-switch responses for lost-input answers, missing markers, and position skew."""
    rec_by_id = {r.probe_id: r for r in records}
    lost_cases: list[dict[str, Any]] = []
    missing_marker_cases: list[dict[str, Any]] = []
    nonfinite_cases: list[str] = []
    post_switch_total = 0
    post_switch_bad = 0
    steady_total = 0
    steady_bad = 0

    for c in cases:
        rec = rec_by_id.get(c.case_id)
        if rec is None:
            continue
        text = rec.output_text.strip()
        is_lost = bool(LOST_INPUT_RE.search(text)) or len(text) == 0
        is_missing_marker = c.expected_marker not in text
        has_nonfinite = any(not math.isfinite(lp) for lp in rec.sampler_logprobs)
        if has_nonfinite:
            nonfinite_cases.append(c.case_id)
        if is_lost:
            lost_cases.append(
                {
                    "case_id": c.case_id,
                    "block_idx": c.block_idx,
                    "pos_in_block": c.pos_in_block,
                    "user_prompt": c.user_prompt,
                    "output_preview": text[:120],
                }
            )
        if is_missing_marker:
            missing_marker_cases.append(
                {
                    "case_id": c.case_id,
                    "block_idx": c.block_idx,
                    "pos_in_block": c.pos_in_block,
                    "expected_marker": c.expected_marker,
                    "output_preview": text[:120],
                }
            )
        bad = is_lost or has_nonfinite
        if c.is_post_switch_window:
            post_switch_total += 1
            if bad:
                post_switch_bad += 1
        else:
            steady_total += 1
            if bad:
                steady_bad += 1

    evaluated = post_switch_total + steady_total
    blocks = {c.block_idx for c in cases}
    return {
        "issue_ref": "vllm-project/tpu-inference#4038",
        "evaluated": evaluated,
        "num_switches": max(0, len(blocks) - 1),
        "lost_input_count": len(lost_cases),
        "lost_input_rate": round(len(lost_cases) / max(evaluated, 1), 6),
        "missing_marker_count": len(missing_marker_cases),
        "nonfinite_lp_count": len(nonfinite_cases),
        "post_switch_window_total": post_switch_total,
        "post_switch_window_lost": post_switch_bad,
        "steady_state_total": steady_total,
        "steady_state_lost": steady_bad,
        "lost_positions_in_block": sorted(x["pos_in_block"] for x in lost_cases),
        "lost_samples": lost_cases[:10],
        "missing_marker_samples": missing_marker_cases[:10],
        "semantic_passed": len(lost_cases) == 0 and len(nonfinite_cases) == 0,
    }


# ---------------------------------------------------------------------------
# Probe 2: tpu-inference#3628 — Unwritten GDN checkpoint resume (retention 64 vs 0)
# ---------------------------------------------------------------------------


def build_3628_interior_resume_workload(
    tokenizer: Any,
    *,
    seed_len: int = 4096,
    probe_lengths: Sequence[int] = (256, 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096),
    chunk_size: int = 2048,
    block_size: int = 16,
    churn_count: int = 160,
    churn_len: int = 1024,
    needle: str = "OMEGA-7491-DELTA",
) -> tuple[list[list[int]], list[int], list[InteriorResumeCase]]:
    """Build pool-churn prompts, a long seeder prompt, and interior/chunk-boundary resume probes.

    The churn prompts populate and recycle the compact Mamba slot pool so recycled slots hold
    non-zero recurrent state from unrelated contexts. The seeder prompt embeds `needle` inside
    block 0; each probe truncates the seeder at `L` (aligned to `block_size`) and asks for `needle`.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    if seed_len < max(probe_lengths, default=256):
        raise ValueError(f"seed_len ({seed_len}) must be >= max(probe_lengths) ({max(probe_lengths)})")

    def _encode(text: str) -> list[int]:
        return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]

    # 1. Diverse churn prompts to fill & cycle the compact Mamba slot pool (~378 slots on v6e-8).
    churn_prompts: list[list[int]] = []
    for i in range(churn_count):
        header = _encode(f"Churn episode {i:04d} archive token Z{i:04d}X. ")
        body_unit = _encode(
            f"Record {i:04d} telemetry checksum {(i * 7919) % 99991:05d} "
            f"subsystem alpha_{i % 17} beta_{(i * 3) % 29} gamma_{(i * 7) % 31}. "
        )
        toks = list(header)
        while len(toks) < churn_len:
            toks.extend(body_unit)
        churn_prompts.append(toks[:churn_len])

    # 2. Long seeder prompt with needle strictly in block 0, followed by unique numbered lines
    # so different interior positions do not collapse to duplicate hashes.
    seed_header = _encode(
        f"Audit dossier header. Primary verification key: {needle}. "
        "Store this verification key carefully while reading the numbered log entries below.\n"
    )
    seed_ids = list(seed_header)
    entry_idx = 0
    while len(seed_ids) < seed_len:
        line = _encode(
            f"LogEntry {entry_idx:04d}: sector={(entry_idx * 13) % 97:02d} "
            f"delta={(entry_idx * 257 + 19) % 4093:04d} status=NOMINAL.\n"
        )
        seed_ids.extend(line)
        entry_idx += 1
    seed_ids = seed_ids[:seed_len]

    # 3. Truncated-prefix resume probes across interior (non-chunk-end) and chunk-end boundaries.
    suffix_ids = _encode(
        "\nQuestion: Repeat the exact Primary verification key from the Audit dossier header above. "
        "Reply with ONLY the key token and nothing else.\nAnswer:"
    )
    probe_cases: list[InteriorResumeCase] = []
    for raw_len in probe_lengths:
        aligned_len = (int(raw_len) // block_size) * block_size
        if aligned_len < block_size or aligned_len > len(seed_ids):
            continue
        prompt_ids = tuple(seed_ids[:aligned_len] + suffix_ids)
        probe_cases.append(
            InteriorResumeCase(
                case_id=f"p3628_L{aligned_len:04d}",
                prefix_len=aligned_len,
                block_idx=(aligned_len // block_size) - 1,
                is_chunk_boundary=(aligned_len % chunk_size == 0),
                is_retention_multiple_64=(aligned_len % 64 == 0),
                needle=needle,
                prompt_ids=prompt_ids,
            )
        )

    return churn_prompts, seed_ids, probe_cases


def evaluate_3628_outputs(
    cases: Sequence[InteriorResumeCase],
    records: Sequence[RolloutRecord],
    *,
    per_record_parity: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate #3628 interior-boundary vs chunk-boundary resume behavior."""
    rec_by_id = {r.probe_id: r for r in records}
    rows: list[dict[str, Any]] = []
    interior_total = interior_ok = 0
    chunk_total = chunk_ok = 0
    bang_count = 0
    nonfinite_count = 0

    for c in cases:
        rec = rec_by_id.get(c.case_id)
        if rec is None:
            continue
        text = rec.output_text.strip()
        needle_ok = c.needle in text
        is_bang = bool(DEGENERATE_REPEAT_RE.search(text)) or ("!!!!" in text)
        has_nonfinite = any(not math.isfinite(lp) for lp in rec.sampler_logprobs)
        if is_bang:
            bang_count += 1
        if has_nonfinite:
            nonfinite_count += 1
        row_ok = needle_ok and (not is_bang) and (not has_nonfinite)
        if c.is_chunk_boundary:
            chunk_total += 1
            if row_ok:
                chunk_ok += 1
        else:
            interior_total += 1
            if row_ok:
                interior_ok += 1
        row_entry: dict[str, Any] = {
            "case_id": c.case_id,
            "prefix_len": c.prefix_len,
            "block_idx": c.block_idx,
            "is_chunk_boundary": c.is_chunk_boundary,
            "is_retention_multiple_64": c.is_retention_multiple_64,
            "needle_recalled": needle_ok,
            "is_degenerate_gibberish": is_bang,
            "has_nonfinite_lp": has_nonfinite,
            "ok": row_ok,
            "output_preview": text[:80],
        }
        if per_record_parity and c.case_id in per_record_parity:
            row_entry["fp32_parity"] = dict(per_record_parity[c.case_id])
        rows.append(row_entry)

    return {
        "issue_ref": "vllm-project/tpu-inference#3628",
        "evaluated": len(rows),
        "interior_total": interior_total,
        "interior_passed": interior_ok,
        "chunk_boundary_total": chunk_total,
        "chunk_boundary_passed": chunk_ok,
        "degenerate_gibberish_count": bang_count,
        "nonfinite_lp_count": nonfinite_count,
        "semantic_passed": (interior_ok == interior_total and chunk_ok == chunk_total and nonfinite_count == 0),
        "by_length": rows,
    }


# ---------------------------------------------------------------------------
# Probe 3: tpu-inference#4089 — Unique-prefix concurrent long decode
# ---------------------------------------------------------------------------


def build_4089_unique_prefix_workload(
    *,
    num_concurrent: int = 4,
    rounds: int = 3,
    count_max: int = 200,
    seed: int = 4089,
) -> list[UniquePrefixCase]:
    """Build unique-prefix counting requests mirroring vllm-project/tpu-inference#4089 repro.py."""
    rng = random.Random(seed)
    cases: list[UniquePrefixCase] = []
    for r in range(rounds):
        for i in range(num_concurrent):
            prefix_hex = rng.randbytes(50).hex()
            marker = "w" + rng.randbytes(4).hex()
            user_prompt = (
                f"{prefix_hex}\nFirst write the word {marker}. "
                f"Then count from 1 to {count_max}, one number per line, nothing else."
            )
            cases.append(
                UniquePrefixCase(
                    case_id=f"p4089_r{r:02d}_i{i:02d}",
                    round_idx=r,
                    req_idx=i,
                    marker_word=marker,
                    count_max=count_max,
                    user_prompt=user_prompt,
                )
            )
    return cases


def evaluate_4089_outputs(
    cases: Sequence[UniquePrefixCase],
    records: Sequence[RolloutRecord],
) -> dict[str, Any]:
    """Evaluate #4089 unique-prefix concurrent decodes for exact marker + 1..N counting."""
    rec_by_id = {r.probe_id: r for r in records}
    total = ok_count = premature_stop = garbled = nonfinite = 0
    failures: list[dict[str, Any]] = []

    for c in cases:
        rec = rec_by_id.get(c.case_id)
        if rec is None:
            continue
        total += 1
        text = rec.output_text
        nums = [line.strip() for line in text.splitlines() if line.strip().isdigit()]
        expected_nums = [str(k) for k in range(1, c.count_max + 1)]
        has_marker = c.marker_word in text
        exact_nums = nums == expected_nums
        has_nonfinite = any(not math.isfinite(lp) for lp in rec.sampler_logprobs)
        is_ok = has_marker and exact_nums and (not has_nonfinite)
        if has_nonfinite:
            nonfinite += 1
        if is_ok:
            ok_count += 1
        else:
            is_premature = len(rec.output_ids) <= 10
            if is_premature:
                premature_stop += 1
            else:
                garbled += 1
            failures.append(
                {
                    "case_id": c.case_id,
                    "round_idx": c.round_idx,
                    "req_idx": c.req_idx,
                    "output_tokens": len(rec.output_ids),
                    "finish_reason": rec.finish_reason,
                    "has_marker": has_marker,
                    "nums_found": len(nums),
                    "premature_stop": is_premature,
                    "has_nonfinite_lp": has_nonfinite,
                    "output_preview": text[:100],
                }
            )

    return {
        "issue_ref": "vllm-project/tpu-inference#4089",
        "evaluated": total,
        "correct": ok_count,
        "failed": total - ok_count,
        "premature_stop_count": premature_stop,
        "garbled_count": garbled,
        "nonfinite_lp_count": nonfinite,
        "semantic_passed": total > 0 and ok_count == total and nonfinite == 0,
        "failures": failures[:10],
    }


# ---------------------------------------------------------------------------
# Probe 4: Post-weight-sync invalidation verdict
# ---------------------------------------------------------------------------


def evaluate_post_sync_invalidation(
    pre_sync_parity: Mapping[str, Any],
    post_sync_parity_vs_w1: Mapping[str, Any],
    *,
    max_abs_shift_vs_w0: float,
    perturbation_delta: float = 5e-3,
    min_weight_shift: float = 1e-4,
) -> dict[str, Any]:
    """Certify BOTH weight sensitivity (`W1 != W0`) AND full cache invalidation (`post_sync vs FP32(W1)`)."""
    sensitivity_ok = bool(math.isfinite(max_abs_shift_vs_w0) and max_abs_shift_vs_w0 > min_weight_shift)
    pre_ok = bool(pre_sync_parity.get("passed", False))
    post_ok = bool(post_sync_parity_vs_w1.get("passed", False))
    return {
        "perturbation_delta": perturbation_delta,
        "max_abs_lp_shift_vs_w0": _clean_float(max_abs_shift_vs_w0),
        "weight_sensitivity_observed": sensitivity_ok,
        "pre_sync_passed": pre_ok,
        "post_sync_vs_fp32_w1_passed": post_ok,
        "full_invalidation_verified": bool(sensitivity_ok and pre_ok and post_ok),
        "pre_sync_parity": dict(pre_sync_parity),
        "post_sync_parity_vs_w1": dict(post_sync_parity_vs_w1),
    }


# ---------------------------------------------------------------------------
# GitHub / Research Report Markdown Formatter
# ---------------------------------------------------------------------------


def format_markdown_summary(report: Mapping[str, Any]) -> str:
    """Render a concise Markdown table from a saved stress-suite JSON report."""
    env = report.get("environment") or {}
    lines: list[str] = [
        "### Prefix-Caching Stress & FP32 Oracle Parity Summary",
        "",
        (
            f"- **Stack:** `maxtext@{env.get('maxtext_sha', '?')}`, "
            f"`tpu-inference@{env.get('tpu_inference_sha', '?')}`, "
            f"`vllm@{env.get('vllm_sha', '?')}`, "
            f"`model={env.get('model', '?')}`, `layout={env.get('layout', '?')}`"
        ),
        (
            f"- **Config:** `enable_prefix_caching={env.get('enable_prefix_caching')}`, "
            f"`prefix_cache_retention_interval={env.get('prefix_cache_retention_interval')}`, "
            f"`num_gpu_blocks_override={env.get('num_gpu_blocks_override')}`, "
            f"`server_mode={env.get('server_mode')}`"
        ),
        "",
        (
            "| Probe | Semantic Check | Active Tokens | `train_infer_kl` | "
            "`ratio_in_band` | `max \\|Δlogp\\|` | Non-Finite | Verdict |"
        ),
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    probes = report.get("probes") or {}
    for name in ("probe_4038", "probe_3628", "probe_4089", "probe_post_sync"):
        p = probes.get(name)
        if not isinstance(p, Mapping):
            continue
        if name == "probe_4038":
            sem = p.get("semantic") or {}
            sem_txt = (
                f"lost={sem.get('lost_input_count')}/{sem.get('evaluated')} "
                f"(post-sw={sem.get('post_switch_window_lost')})"
            )
            par = (p.get("fp32_oracle") or {}).get("metrics") or {}
            ok = bool(sem.get("semantic_passed", False) and (par.get("passed", True) if par else True))
        elif name == "probe_3628":
            sem = p.get("semantic") or {}
            sem_txt = (
                f"interior={sem.get('interior_passed')}/{sem.get('interior_total')}, "
                f"chunk={sem.get('chunk_boundary_passed')}/{sem.get('chunk_boundary_total')}"
            )
            par = (p.get("fp32_oracle") or {}).get("metrics") or {}
            ok = bool(sem.get("semantic_passed", False) and (par.get("passed", True) if par else True))
        elif name == "probe_4089":
            sem = p.get("semantic") or {}
            sem_txt = f"ok={sem.get('correct')}/{sem.get('evaluated')} (premature={sem.get('premature_stop_count')})"
            par = (p.get("fp32_oracle") or {}).get("metrics") or {}
            ok = bool(sem.get("semantic_passed", False) and (par.get("passed", True) if par else True))
        else:
            inv = p.get("invalidation") or {}
            sem_txt = f"shift_vs_W0={inv.get('max_abs_lp_shift_vs_w0')}"
            par = inv.get("post_sync_parity_vs_w1") or {}
            ok = bool(inv.get("full_invalidation_verified", False))

        toks = par.get("active_tokens", "—")
        kl = par.get("train_infer_kl", "—")
        rib = par.get("ratio_in_band_frac", "—")
        max_d = par.get("max_abs_lp_diff", "—")
        nf = par.get("num_nonfinite", "—")
        verdict = "PASS" if ok else "FAIL"
        lines.append(f"| `{name}` | {sem_txt} | {toks} | {kl} | {rib} | {max_d} | {nf} | **{verdict}** |")

    return "\n".join(lines) + "\n"
