"""MaxText rl.yml 32k sharding, vLLM-TPU rollout boot, FP32 verification, and nested-scan HBM release helpers."""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import optax

from qwen35_tpu_rl.config import xla_cache_uri

BYTES_PER_GIB = 1024**3


def snapshot_hbm_gb() -> dict[str, Any]:
    """Read per-chip live and peak HBM in both decimal GB (/1e9) and binary GiB (/1024^3)."""
    live_bytes_total = sum(int(arr.nbytes) for arr in jax.live_arrays() if hasattr(arr, "nbytes"))
    per_chip_peak_gb: list[float] = []
    per_chip_in_use_gb: list[float] = []
    per_chip_peak_gib: list[float] = []
    for dev in jax.devices():
        stats = dev.memory_stats() or {}
        peak_b = int(stats.get("peak_bytes_in_use", 0))
        live_b = int(stats.get("bytes_in_use", 0))
        per_chip_peak_gb.append(round(peak_b / 1e9, 3))
        per_chip_in_use_gb.append(round(live_b / 1e9, 3))
        per_chip_peak_gib.append(round(peak_b / BYTES_PER_GIB, 3))
    return {
        "live_arrays_gb": round(live_bytes_total / 1e9, 3),
        "total_in_use_gb": round(sum(per_chip_in_use_gb), 3),
        "total_peak_gb": round(sum(per_chip_peak_gb), 3),
        "max_chip_peak_gb": max(per_chip_peak_gb) if per_chip_peak_gb else 0.0,
        "max_chip_peak_gib": max(per_chip_peak_gib) if per_chip_peak_gib else 0.0,
        "per_chip_peak_gb": per_chip_peak_gb,
        "per_chip_in_use_gb": per_chip_in_use_gb,
    }


def assert_fp32_trainer_and_opt(actor_model: Any, optimizer: Any) -> dict[str, Any]:
    """Fail-closed check that trainer parameters and AdamW mu/nu states are strictly float32."""
    from flax import nnx

    param_leaves = jax.tree_util.tree_leaves(nnx.state(actor_model, nnx.Param))
    param_dtypes = sorted({str(getattr(x, "dtype", type(x))) for x in param_leaves if hasattr(x, "dtype")})
    if param_dtypes != ["float32"]:
        raise RuntimeError(f"Expected float32 trainer params, got {param_dtypes}")

    opt_state_type = getattr(nnx, "OptimizerState", None) or getattr(getattr(nnx, "optimizer", None), "OptState", None)
    opt_state = nnx.state(optimizer, opt_state_type) if opt_state_type is not None else nnx.state(optimizer)
    opt_arrays = [
        x
        for x in jax.tree_util.tree_leaves(opt_state)
        if hasattr(x, "dtype") and getattr(x, "ndim", 0) > 0 and jnp.issubdtype(x.dtype, jnp.floating)
    ]
    opt_dtypes = sorted({str(x.dtype) for x in opt_arrays})
    if not opt_arrays or opt_dtypes != ["float32"]:
        raise RuntimeError(f"Expected float32 AdamW mu/nu states, got count={len(opt_arrays)} dtypes={opt_dtypes}")
    return {
        "param_leaf_count": len(param_leaves),
        "param_dtypes": param_dtypes,
        "opt_state_leaf_count": len(opt_arrays),
        "opt_state_dtypes": opt_dtypes,
    }


def build_maxtext_rl_argv(
    config: dict[str, Any],
    orbax_items: str,
    *,
    max_target_length: int,
    decoder_input_remat: str = "device",
    weight_dtype: str | None = None,
    use_tokamax_gdn: bool | None = None,
    gdn_float32_compute: bool = False,
    for_rl_rollout: bool = False,
    hf_model_dir: Path | None = None,
    vllm_additional_config: dict[str, Any] | None = None,
    layout_cfg: dict[str, Any] | None = None,
    enable_prefix_caching: bool = True,
    hbm_utilization: float = 0.78,
    per_device_batch_size: int = 1,
    remat_policy: str | None = None,
    qkv_proj_remat: str = "remat",
    attn_proj_remat: str | None = None,
    gdn_in_proj_kernel_order: bool = True,
    packing: bool = False,
) -> list[str]:
    """Construct MaxText RLConfig CLI argv with independent attention vs. GDN `qkv_proj` remat knobs."""
    ps = config["precision_and_sharding"]
    hw = config["hardware"]
    model_cfg = config["model"]
    stack = config["runtime_stack"]
    rollout = config["rollout"]

    w_dtype = weight_dtype or str(ps["trainer_weight_dtype"])
    tokamax_flag = bool(model_cfg["use_tokamax_gdn"]) if use_tokamax_gdn is None else use_tokamax_gdn
    eff_remat = str(remat_policy or ps["remat_policy"])
    eff_attn_remat = qkv_proj_remat if attn_proj_remat is None else attn_proj_remat
    yml_path = str(stack["maxtext_rl_yml_path"])

    argv: list[str] = [
        sys.argv[0],
        yml_path,
        f"model_name={model_cfg['maxtext_model_name']}",
        f"load_parameters_path={orbax_items}",
        "use_pathways=false",
        f"chips_per_vm={hw['chips_per_vm']}",
        "use_multimodal=false",
        "use_mrope=true",
        f"attention={ps['attention']}",
        f"use_tokamax_gdn={str(tokamax_flag).lower()}",
        f"gdn_chunk_size={model_cfg['gdn_chunk_size']}",
        f"gdn_float32_compute={str(gdn_float32_compute).lower()}",
        f"gdn_in_proj_kernel_order={str(gdn_in_proj_kernel_order).lower()}",
        f"packing={str(packing).lower()}",
        f"logits_dot_in_fp32={str(ps['logits_dot_in_fp32']).lower()}",
        f"cast_logits_to_fp32={str(ps['cast_logits_to_fp32']).lower()}",
        f"remat_policy={eff_remat}",
        "scan_layers=true",
        f"per_device_batch_size={int(per_device_batch_size)}",
        f"max_target_length={max_target_length}",
        f"ici_tensor_parallelism={ps['ici_tensor_parallelism']}",
        f"ici_fsdp_parallelism={ps['ici_fsdp_parallelism']}",
        f"dtype={ps['trainer_dtype']}",
        f"weight_dtype={w_dtype}",
        "skip_jax_distributed_system=true",
    ]
    if eff_remat == "custom":
        argv.extend(
            [
                f"decoder_layer_input={decoder_input_remat}",
                f"query_proj={eff_attn_remat}",
                f"key_proj={eff_attn_remat}",
                f"value_proj={eff_attn_remat}",
                f"qkv_proj={qkv_proj_remat}",
            ]
        )
    if for_rl_rollout:
        assert hf_model_dir is not None and layout_cfg is not None
        argv.extend(
            [
                f"tokenizer_path={hf_model_dir}",
                f"enable_prefix_caching={str(enable_prefix_caching).lower()}",
                f"hbm_utilization_vllm={hbm_utilization}",
                f"free_kv_cache_during_weight_sync={str(rollout['free_kv_cache_during_weight_sync']).lower()}",
                f"rollout_tensor_parallelism={layout_cfg['tensor_parallel_size']}",
                f"max_num_seqs={layout_cfg['max_num_seqs']}",
                f"rl.reshard_chunk_size={rollout['reshard_chunk_size']}",
                f"vllm_additional_config={json.dumps(vllm_additional_config or {})}",
            ]
        )
    return argv


def build_maxtext_rl_config(
    config: dict[str, Any],
    orbax_items: str,
    *,
    max_target_length: int,
    decoder_input_remat: str = "device",
    weight_dtype: str | None = None,
    use_tokamax_gdn: bool | None = None,
    gdn_float32_compute: bool = False,
    for_rl_rollout: bool = False,
    hf_model_dir: Path | None = None,
    vllm_additional_config: dict[str, Any] | None = None,
    layout_cfg: dict[str, Any] | None = None,
    enable_prefix_caching: bool = True,
    hbm_utilization: float = 0.78,
    per_device_batch_size: int = 1,
    remat_policy: str | None = None,
    qkv_proj_remat: str = "remat",
    attn_proj_remat: str | None = None,
    gdn_in_proj_kernel_order: bool = True,
    packing: bool = False,
) -> Any:
    """Build a MaxText RLConfig inheriting `rl.yml`'s sharding rules and projection remat controls.

    When `attn_proj_remat` is omitted, `query_proj`/`key_proj`/`value_proj` follow `qkv_proj_remat`
    (matching our original sweep). Pass both explicitly to isolate the 8 attention layers from
    Qwen3.5-9B's 24 Gated DeltaNet layers (`qkv_proj`).
    """
    from maxtext.configs import pyconfig, types

    argv = build_maxtext_rl_argv(
        config,
        orbax_items,
        max_target_length=max_target_length,
        decoder_input_remat=decoder_input_remat,
        weight_dtype=weight_dtype,
        use_tokamax_gdn=use_tokamax_gdn,
        gdn_float32_compute=gdn_float32_compute,
        for_rl_rollout=for_rl_rollout,
        hf_model_dir=hf_model_dir,
        vllm_additional_config=vllm_additional_config,
        layout_cfg=layout_cfg,
        enable_prefix_caching=enable_prefix_caching,
        hbm_utilization=hbm_utilization,
        per_device_batch_size=per_device_batch_size,
        remat_policy=remat_policy,
        qkv_proj_remat=qkv_proj_remat,
        attn_proj_remat=attn_proj_remat,
        gdn_in_proj_kernel_order=gdn_in_proj_kernel_order,
        packing=packing,
    )
    return pyconfig.initialize(argv, config_class=types.RLConfig)


def resolve_hbm_utilization(
    rollout_cfg: dict[str, Any],
    *,
    create_optimizer_first: bool,
    hbm_utilization: float | None = None,
) -> float:
    """Resolve effective vLLM HBM utilization, honoring explicit caller overrides even when colocated."""
    default_util = (
        rollout_cfg["hbm_utilization_colocated"] if create_optimizer_first else rollout_cfg["hbm_utilization_serving"]
    )
    return float(default_util if hbm_utilization is None else hbm_utilization)


def build_rollout_vllm_kwargs(
    rollout_cfg: Mapping[str, Any],
    *,
    enable_prefix_caching: bool = True,
    prefix_cache_retention_interval: int | None = None,
    num_gpu_blocks_override: int | None = None,
    max_num_batched_tokens: int | None = None,
    block_size: int | None = None,
) -> dict[str, Any]:
    """Construct vLLM kwargs for `MaxTextForCausalLM` with explicit stress-probe overrides."""
    vllm_kwargs: dict[str, Any] = {
        "hf_overrides": {"architectures": ["MaxTextForCausalLM"]},
        "enable_prefix_caching": bool(enable_prefix_caching),
        "dtype": str(rollout_cfg["dtype"]),
        "kv_cache_dtype": str(rollout_cfg["kv_cache_dtype"]),
        "disable_log_stats": False,
    }
    if enable_prefix_caching:
        eff_retention = (
            int(rollout_cfg["prefix_cache_retention_interval"])
            if prefix_cache_retention_interval is None
            else int(prefix_cache_retention_interval)
        )
        if eff_retention < 0:
            raise ValueError(f"prefix_cache_retention_interval must be >= 0, got {eff_retention}")
        vllm_kwargs["prefix_cache_retention_interval"] = eff_retention
    if num_gpu_blocks_override is not None:
        if int(num_gpu_blocks_override) <= 0:
            raise ValueError(f"num_gpu_blocks_override must be > 0, got {num_gpu_blocks_override}")
        vllm_kwargs["num_gpu_blocks_override"] = int(num_gpu_blocks_override)
    if max_num_batched_tokens is not None:
        if int(max_num_batched_tokens) <= 0:
            raise ValueError(f"max_num_batched_tokens must be > 0, got {max_num_batched_tokens}")
        vllm_kwargs["max_num_batched_tokens"] = int(max_num_batched_tokens)
    if block_size is not None:
        if int(block_size) <= 0:
            raise ValueError(f"block_size must be > 0, got {block_size}")
        vllm_kwargs["block_size"] = int(block_size)
    return vllm_kwargs


def boot_maxtext_vllm_rollout(
    config: dict[str, Any],
    hf_model_dir: Path,
    orbax_items: str,
    *,
    layout_name: str = "layout_a",
    enable_prefix_caching: bool = True,
    hbm_utilization: float | None = None,
    trainer_weight_dtype: str = "float32",
    server_mode: bool = False,
    create_optimizer_first: bool = True,
    learning_rate: float = 5e-6,
    prefix_cache_retention_interval: int | None = None,
    num_gpu_blocks_override: int | None = None,
    max_model_len: int | None = None,
    max_num_batched_tokens: int | None = None,
    block_size: int | None = None,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Boot MaxTextVllmRollout cleanly with FP32 actor/optimizer initialized first and verified mesh axes.

    Returns `(rollout, actor_model, optimizer_or_none, tokenizer, rollout_cfg, mesh)`.
    """
    from flax import nnx
    from maxtext.integration.vllm.maxtext_vllm_rollout import MaxTextVllmRollout
    from maxtext.utils import model_creation_utils
    from transformers import AutoTokenizer
    from tunix.rl.rollout import base_rollout

    r_cfg = config["rollout"]
    ps = config["precision_and_sharding"]
    layout = r_cfg["layouts"][layout_name]
    eff_util = resolve_hbm_utilization(
        r_cfg, create_optimizer_first=create_optimizer_first, hbm_utilization=hbm_utilization
    )
    eff_max_model_len = 32768 if max_model_len is None else int(max_model_len)
    if eff_max_model_len < 512:
        raise ValueError(f"max_model_len must be >= 512, got {eff_max_model_len}")
    tokenizer = AutoTokenizer.from_pretrained(str(hf_model_dir), trust_remote_code=False)

    sharding_strategy: dict[str, Any] = {"enable_dp_attention": bool(layout["enable_dp_attention"])}
    if layout.get("attn_dp_size") is not None:
        sharding_strategy["attn_dp_size"] = int(layout["attn_dp_size"])

    vllm_additional_config: dict[str, Any] = {
        "maxtext_config": {
            "model_name": str(config["model"]["maxtext_model_name"]),
            "use_multimodal": False,
            "use_tokamax_gdn": bool(config["model"]["use_tokamax_gdn"]),
            "gdn_chunk_size": int(config["model"]["gdn_chunk_size"]),
            "log_config": False,
        },
        "sharding": {"sharding_strategy": sharding_strategy},
        "enable_continue_decode": bool(r_cfg["enable_continue_decode"]),
        "max_decode_steps": int(r_cfg["max_decode_steps"]),
    }

    cfg = build_maxtext_rl_config(
        config,
        orbax_items,
        max_target_length=eff_max_model_len,
        decoder_input_remat=str(ps["decoder_layer_input_remat"]),
        weight_dtype=trainer_weight_dtype,
        for_rl_rollout=True,
        hf_model_dir=hf_model_dir,
        vllm_additional_config=vllm_additional_config,
        layout_cfg=layout,
        enable_prefix_caching=enable_prefix_caching,
        hbm_utilization=eff_util,
    )
    actor_model, mesh = model_creation_utils.from_pretrained(
        cfg, wrap_with_tunix_adapter=True, tokenizer_pad_id=tokenizer.pad_token_id
    )
    actor_model.use_no_op_mappings = True

    optimizer: Any = None
    if create_optimizer_first:
        with mesh:
            optimizer = nnx.Optimizer(actor_model, optax.adamw(learning_rate=learning_rate), wrt=nnx.Param)

    vllm_kwargs = build_rollout_vllm_kwargs(
        r_cfg,
        enable_prefix_caching=enable_prefix_caching,
        prefix_cache_retention_interval=prefix_cache_retention_interval,
        num_gpu_blocks_override=num_gpu_blocks_override,
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
    )

    rollout_cfg = base_rollout.RolloutConfig(
        max_tokens_to_generate=256,
        max_prompt_length=max(256, eff_max_model_len - 256),
        kv_cache_size=eff_max_model_len,
        temperature=0.7,
        top_p=0.95,
        return_logprobs=True,
        tensor_parallel_size=int(layout["tensor_parallel_size"]),
        data_parallel_size=int(layout["data_parallel_size"]),
        rollout_vllm_model_version=str(hf_model_dir),
        rollout_vllm_hf_config_path=str(hf_model_dir),
        rollout_vllm_hbm_utilization=eff_util,
        rollout_vllm_tpu_backend_type="maxtext",
        rollout_vllm_init_with_random_weights=True,
        rollout_vllm_additional_config=vllm_additional_config,
        rollout_vllm_max_num_seqs=int(layout["max_num_seqs"]),
        rollout_vllm_async_scheduling=bool(r_cfg["async_scheduling"]),
        rollout_vllm_server_mode=server_mode,
        # Avoid VllmSampler self._postprocessed race across concurrent HTTP request threads.
        rollout_vllm_overlap_postprocessing=not server_mode,
        rollout_vllm_enable_dp_attention=bool(layout["enable_dp_attention"]),
        rollout_vllm_reshard_chunk_size=int(r_cfg["reshard_chunk_size"]),
        rollout_vllm_free_kv_cache_during_weight_sync=bool(r_cfg["free_kv_cache_during_weight_sync"]),
        rollout_vllm_kwargs=vllm_kwargs,
    )
    rollout = MaxTextVllmRollout(
        rollout_actor=actor_model,
        tokenizer=tokenizer,
        mesh=mesh,
        rollout_config=rollout_cfg,
        maxtext_config=cfg,
        cache_config_or_size=eff_max_model_len,
    )

    r_mesh = getattr(rollout._sampler, "mesh", None) or getattr(rollout, "mesh", None)
    if r_mesh is not None and hasattr(r_mesh, "shape"):
        ms = dict(r_mesh.shape)
        if "attn_dp" in ms and int(ms["attn_dp"]) != int(layout["expected_mesh_attn_dp"]):
            raise RuntimeError(f"Layout {layout_name} expected attn_dp={layout['expected_mesh_attn_dp']}, got {ms}")
        if "model" in ms and int(ms["model"]) != int(layout["expected_mesh_model"]):
            raise RuntimeError(f"Layout {layout_name} expected model={layout['expected_mesh_model']}, got {ms}")
    return rollout, actor_model, optimizer, tokenizer, rollout_cfg, mesh


def _flatten_nested_keys(tree: Any, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], Any]:
    if isinstance(tree, Mapping):
        out: dict[tuple[str, ...], Any] = {}
        for k, v in tree.items():
            out.update(_flatten_nested_keys(v, (*prefix, str(k))))
        return out
    return {prefix: tree}


def align_release_key_tree(
    unrolled_src: Mapping[str, Any],
    tgt_flat_keys: set[tuple[str, ...]],
    *,
    require_exact_target_match: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Strip wrapper roots, align leading prefix to sampler keys, and report full key-set diagnostics."""
    core: Any = unrolled_src
    while isinstance(core, Mapping) and len(core) == 1 and next(iter(core)) in ("base", "model"):
        if "decoder" in core or "token_embedder" in core:
            break
        core = next(iter(core.values()))

    prefix: tuple[str, ...] = ()
    for k in sorted(tgt_flat_keys):
        if "decoder" in k:
            prefix = k[: k.index("decoder")]
            break

    wrapped: Any = core
    for part in reversed(prefix):
        wrapped = {part: wrapped}

    src_keys = set(_flatten_nested_keys(wrapped).keys())
    matched = src_keys & tgt_flat_keys
    missing_target = sorted("/".join(k) for k in (tgt_flat_keys - src_keys))
    extra_src = sorted("/".join(k) for k in (src_keys - tgt_flat_keys))
    diag: dict[str, Any] = {
        "prefix": list(prefix),
        "matched_keys": len(matched),
        "expected_target_keys": len(tgt_flat_keys),
        "missing_target_keys_count": len(missing_target),
        "missing_target_keys_sample": missing_target[:10],
        "extra_src_keys_count": len(extra_src),
        "extra_src_keys_sample": extra_src[:10],
    }
    if require_exact_target_match and missing_target:
        raise RuntimeError(
            f"align_release_key_tree missing {len(missing_target)} sampler keys: {missing_target[:5]}"
        )
    if len(matched) == 0:
        raise RuntimeError(f"align_release_key_tree matched 0 keys (prefix={prefix})")
    return wrapped, diag


def build_release_src_state(
    actor_model: Any,
    rollout: Any,
    *,
    require_exact_target_match: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Unroll scanned actor nnx.Param state, align leading prefix to rollout, and return key-set diagnostics."""
    from flax import nnx
    from maxtext.integration.vllm.maxtext_vllm_rollout import unroll_nested_block_scan
    from tunix.generate import utils as tunix_gen_utils

    unrolled = unroll_nested_block_scan(nnx.state(actor_model, nnx.Param))
    tgt_flat = tunix_gen_utils._flatten_state(rollout._sampler.transformer_state)
    tgt_keys = {tuple(str(p) for p in k) for k in tgt_flat}
    wrapped, diag = align_release_key_tree(
        unrolled, tgt_keys, require_exact_target_match=require_exact_target_match
    )
    if diag["matched_keys"] < 100:
        raise RuntimeError(
            f"build_release_src_state matched only {diag['matched_keys']}/{diag['expected_target_keys']} keys "
            f"(prefix={diag['prefix']}, missing={diag['missing_target_keys_sample'][:3]})"
        )
    return wrapped, diag


def release_rollout_verified(
    rollout: Any,
    actor_model: Any,
    *,
    min_drop_gb: float = 30.0,
    require_exact_target_match: bool = False,
) -> dict[str, Any]:
    """Free rollout caches and weights with aligned unrolled keys and full key-set + HBM diagnostics."""
    before = snapshot_hbm_gb()
    src_state, key_diag = build_release_src_state(
        actor_model, rollout, require_exact_target_match=require_exact_target_match
    )
    rollout.release_for_training(free_weights=True, src_state=src_state)
    after = snapshot_hbm_gb()
    drop_gb = round(before["total_in_use_gb"] - after["total_in_use_gb"], 3)
    if drop_gb < min_drop_gb:
        raise RuntimeError(
            f"release_for_training freed only {drop_gb} GB (< {min_drop_gb} GB; "
            f"matched={key_diag['matched_keys']}/{key_diag['expected_target_keys']})"
        )
    return {
        "matched_param_keys": key_diag["matched_keys"],
        "expected_target_keys": key_diag["expected_target_keys"],
        "missing_target_keys_count": key_diag["missing_target_keys_count"],
        "missing_target_keys_sample": key_diag["missing_target_keys_sample"],
        "extra_src_keys_count": key_diag["extra_src_keys_count"],
        "hbm_before_release_gb": before["total_in_use_gb"],
        "hbm_after_release_gb": after["total_in_use_gb"],
        "hbm_freed_gb": drop_gb,
    }


def read_prefix_cache_metrics(rollout: Any) -> dict[str, float]:
    """Read `vllm:prefix_cache_queries` and `vllm:prefix_cache_hits` from a live engine."""
    sampler = getattr(rollout, "_sampler", None)
    engine = getattr(getattr(sampler, "_driver", None), "llm_engine", None) or getattr(sampler, "llm", None)
    if engine is None or not hasattr(engine, "get_metrics"):
        return {}
    out: dict[str, float] = {}
    for metric in engine.get_metrics() or []:
        name = getattr(metric, "name", "")
        if "prefix_cache" in name:
            val = getattr(metric, "value", None)
            if val is not None:
                out[name] = float(val)
    queries = out.get("vllm:prefix_cache_queries", 0.0)
    hits = out.get("vllm:prefix_cache_hits", 0.0)
    if queries > 0:
        out["hit_rate"] = round(hits / queries, 4)
    return out


def stop_rollout(rollout: Any) -> None:
    """Safely stop the underlying VllmSampler."""
    sampler = getattr(rollout, "_sampler", None)
    if sampler is not None and hasattr(sampler, "stop"):
        sampler.stop()


def configure_jax_xla_cache(config: dict[str, Any]) -> str:
    """Configure persistent JAX compilation cache at `<xla_cache_uri>/jax`."""
    uri = xla_cache_uri(config, "jax")
    jax.config.update("jax_compilation_cache_dir", uri)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    return uri
