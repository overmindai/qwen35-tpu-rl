"""Offline E2E tests for the dual-mode OpenAI HTTP TITO bridge, compaction rotation, and Parquet export."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import httpx
import pyarrow.parquet as pq
import pytest

from qwen35_tpu_rl.config import load_config
from qwen35_tpu_rl.maxtext_sharding import (
    align_release_key_tree,
    build_maxtext_rl_argv,
    resolve_hbm_utilization,
)
from qwen35_tpu_rl.rollout_bridge import OpenAITitoBridgeServer, UpstreamResponse, run_with_bridge
from qwen35_tpu_rl.schemas import (
    parse_session_id,
    parse_sse_assistant_message,
    trajectory_item_to_segment,
    write_segments_parquet,
)


class _FakeDualBackend:
    """In-memory mock Tunix backend recording stateless eval vs. stateful multi-segment sessions."""

    def __init__(self, model_id: str = "Qwen/Qwen3.5-9B") -> None:
        self._model_id = model_id
        self.sessions: dict[str, list[dict[str, Any]]] = {}
        self.eval_payloads: list[dict[str, Any]] = []

    @property
    def model_id(self) -> str:
        return self._model_id

    async def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None

    async def chat_eval(self, payload: dict[str, Any]) -> UpstreamResponse:
        self.eval_payloads.append(payload)
        if payload.get("stream"):
            chunk = {
                "id": "cmpl-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Summary ok"}}],
            }
            sse = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
            return UpstreamResponse(200, "text/event-stream", sse.encode("utf-8"))
        body = {
            "id": "cmpl-eval",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Compacted state."}}],
        }
        return UpstreamResponse(200, "application/json", json.dumps(body).encode("utf-8"))

    async def chat_session(self, session_id: str, payload: dict[str, Any]) -> UpstreamResponse:
        turns = self.sessions.setdefault(session_id, [])
        turns.append(payload)
        body = {
            "id": f"cmpl-{session_id}-{len(turns)}",
            "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"turn-{len(turns)}"}}],
        }
        return UpstreamResponse(200, "application/json", json.dumps(body).encode("utf-8"))

    async def finalize_session(self, session_id: str, episode_id: str, segment_id: int) -> dict[str, Any]:
        if session_id not in self.sessions:
            raise KeyError(f"Unknown session_id: {session_id}")
        n_turns = len(self.sessions[session_id])
        fake_item = type(
            "TrajectoryItem",
            (),
            {
                "traj": {
                    "prompt_tokens": [10, 11, 12],
                    "conversation_tokens": [100, 101, 200, 201] * n_turns,
                    "conversation_masks": [1, 1, 0, 0] * n_turns,
                    "old_logprobs": [-0.2, -0.3, 0.0, 0.0] * n_turns,
                    "status": "COMPLETED",
                    "session_metrics": {"tito_prefix_hit_rate": 1.0},
                    "assistant_turn_lengths": [2] * n_turns,
                },
                "metadata": {"template_thinking_preserved": True},
            },
        )()
        return trajectory_item_to_segment(
            fake_item, episode_id=episode_id, segment_id=segment_id, session_id=session_id
        )


def test_parse_session_id_and_rejects_traversal() -> None:
    assert parse_session_id("ep_42__seg_0") == ("ep_42", 0)
    assert parse_session_id("ep_42__seg_2") == ("ep_42", 2)
    assert parse_session_id("simple-session") == ("simple-session", 0)
    for bad in ("", "../escape", "a/b", "a\\b", ".hidden"):
        with pytest.raises(ValueError):
            parse_session_id(bad)


def test_bridge_refuses_wildcard_bind() -> None:
    with pytest.raises(ValueError, match="0.0.0.0"):
        OpenAITitoBridgeServer(_FakeDualBackend(), host="0.0.0.0", port=0)


def test_resolve_hbm_utilization_honors_explicit_override_when_colocated() -> None:
    rollout_cfg = {"hbm_utilization_colocated": 0.78, "hbm_utilization_serving": 0.85}
    assert resolve_hbm_utilization(rollout_cfg, create_optimizer_first=True) == 0.78
    assert resolve_hbm_utilization(rollout_cfg, create_optimizer_first=False) == 0.85
    assert resolve_hbm_utilization(rollout_cfg, create_optimizer_first=True, hbm_utilization=0.82) == 0.82
    assert resolve_hbm_utilization(rollout_cfg, create_optimizer_first=False, hbm_utilization=0.88) == 0.88


def test_load_config_expands_empty_env_var_to_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_MODEL_DIR", "")
    cfg = load_config()
    assert cfg["paths"]["hf_model_dir"] == "/dev/shm/qwen3.5-9b-hf"


def test_build_maxtext_rl_argv_supports_independent_attn_and_qkv_remat() -> None:
    cfg = load_config()
    coupled = build_maxtext_rl_argv(cfg, "/dev/shm/ckpt", max_target_length=32768, qkv_proj_remat="remat")
    assert "query_proj=remat" in coupled and "key_proj=remat" in coupled and "value_proj=remat" in coupled
    assert "qkv_proj=remat" in coupled

    split = build_maxtext_rl_argv(
        cfg, "/dev/shm/ckpt", max_target_length=32768, attn_proj_remat="device", qkv_proj_remat="remat"
    )
    assert "query_proj=device" in split and "key_proj=device" in split and "value_proj=device" in split
    assert "qkv_proj=remat" in split


class _ReadOnlyMapping(Mapping[str, Any]):
    """Non-dict Mapping mimicking Flax NNX State / FrozenDict containers."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def test_align_release_key_tree_detects_single_missing_target_key() -> None:
    unrolled = _ReadOnlyMapping(
        {
            "base": _ReadOnlyMapping(
                {
                    "decoder": _ReadOnlyMapping({"layers_0": {"w": 1}, "layers_1": {"w": 2}}),
                    "token_embedder": {"emb": 3},
                }
            )
        }
    )
    tgt_keys = {
        ("model", "decoder", "layers_0", "w"),
        ("model", "decoder", "layers_1", "w"),
        ("model", "token_embedder", "emb"),
    }
    wrapped, diag = align_release_key_tree(unrolled, tgt_keys, require_exact_target_match=True)
    assert "model" in wrapped
    assert diag["matched_keys"] == 3 and diag["missing_target_keys_count"] == 0

    tgt_with_extra = tgt_keys | {("model", "decoder", "layers_2", "w")}
    _, partial = align_release_key_tree(unrolled, tgt_with_extra, require_exact_target_match=False)
    assert partial["matched_keys"] == 3 and partial["missing_target_keys_count"] == 1
    with pytest.raises(RuntimeError, match="missing 1 sampler keys"):
        align_release_key_tree(unrolled, tgt_with_extra, require_exact_target_match=True)


def test_setup_script_quotes_aiohttp_and_exports_xla_cache_uri() -> None:
    root = Path(__file__).resolve().parents[1]
    script = (root / "scripts" / "setup_tpu_vm.sh").read_text(encoding="utf-8")
    assert "-e TPU_XLA_CACHE_URI=" in script
    assert "'aiohttp>=3.10'" in script
    assert "curl -fsSL --retry 3" in script


def test_sanitized_results_json_load_and_contain_no_private_strings() -> None:
    root = Path(__file__).resolve().parents[1]
    disallowed_rx = re.compile(
        r"(?:gs|s3)://|/users/|project-[0-9a-f]{4,}|\bspot_"
        r"|\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
        re.I,
    )
    allowed_exact_strings = {
        "Qwen/Qwen3.5-9B",
        "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "2026-12-21",
        "2026-12-22",
        "tpu",
        "TPU v6 lite",
        "layout_a",
        "layout_a_serving",
        "layout_a0",
        "rl.yml",
        "base.yml",
        "XLA nested-scan S(5) bitcast bug",
        "float32",
        "device",
        "remat",
        "full",
        "64/64",
        "48/64",
    }

    def _collect_strings(obj: Any) -> list[str]:
        if isinstance(obj, str):
            return [obj]
        if isinstance(obj, list):
            return [s for item in obj for s in _collect_strings(item)]
        if isinstance(obj, dict):
            return [s for k, v in obj.items() if k != "schema_note" for s in _collect_strings(v)]
        return []

    for name in ("stage_a_v2_metrics.json", "overnight_v6e_metrics.json", "colocated_32k_rloo_metrics.json"):
        raw = (root / "results" / name).read_text(encoding="utf-8")
        assert disallowed_rx.search(raw) is None, f"Disallowed private pattern matched in {name}"
        data = json.loads(raw)
        assert data["model_id"] == "Qwen/Qwen3.5-9B"
        for val in _collect_strings(data):
            assert val in allowed_exact_strings or val.startswith("RESOURCE_EXHAUSTED: Ran out of memory on HBM"), (
                f"Unexpected string literal in {name}: {val!r}"
            )


def test_dual_mode_bridge_compaction_rotation_and_parquet(tmp_path: Path) -> None:
    backend = _FakeDualBackend()

    async def _exercise(srv: OpenAITitoBridgeServer) -> list[dict[str, Any]]:
        async with httpx.AsyncClient(base_url=srv.base_url, timeout=10.0) as client:
            h = await client.get("/healthz")
            assert h.status_code == 200 and h.json()["status"] == "ok"

            m = await client.get("/v1/models")
            assert m.status_code == 200 and m.json()["data"][0]["id"] == "Qwen/Qwen3.5-9B"

            # 1. Stateless SSE request (/v1/chat/completions)
            sse_resp = await client.post(
                "/v1/chat/completions",
                json={"model": "Qwen/Qwen3.5-9B", "messages": [{"role": "user", "content": "hi"}], "stream": True},
            )
            assert sse_resp.status_code == 200
            parsed = parse_sse_assistant_message(sse_resp.text)
            assert parsed["saw_done"] is True
            assert parsed["message"]["content"] == "Summary ok"

            # 2. Stateful segment 0 (2 turns) -> finalize -> non-recording compaction -> segment 1 -> finalize
            for turn_i in range(2):
                r = await client.post(
                    "/w/ep01__seg_0/v1/chat/completions",
                    json={"model": "Qwen/Qwen3.5-9B", "messages": [{"role": "user", "content": f"t{turn_i}"}]},
                )
                assert r.status_code == 200
            f0 = await client.post("/finalize/ep01__seg_0")
            assert f0.status_code == 200
            seg0 = f0.json()
            assert seg0["episode_id"] == "ep01" and seg0["segment_id"] == 0 and len(seg0["output_ids"]) == 8

            comp = await client.post(
                "/v1/chat/completions",
                json={"model": "Qwen/Qwen3.5-9B", "messages": [{"role": "user", "content": "compact"}]},
            )
            assert comp.status_code == 200

            r1 = await client.post(
                "/w/ep01__seg_1/v1/chat/completions",
                json={"model": "Qwen/Qwen3.5-9B", "messages": [{"role": "user", "content": "continue"}]},
            )
            assert r1.status_code == 200
            f1 = await client.post("/finalize/ep01__seg_1")
            assert f1.status_code == 200
            seg1 = f1.json()
            assert seg1["episode_id"] == "ep01" and seg1["segment_id"] == 1 and len(seg1["output_ids"]) == 4

            # Unknown session returns 404; malformed JSON returns 400
            missing = await client.post("/finalize/ep99__seg_0")
            assert missing.status_code == 404
            bad_json = await client.post(
                "/v1/chat/completions", content=b"{not-json", headers={"Content-Type": "application/json"}
            )
            assert bad_json.status_code == 400
            return [seg0, seg1]

    segments = asyncio.run(run_with_bridge(backend, host="127.0.0.1", port=0, fn=_exercise))
    out_pq = write_segments_parquet(
        segments, tmp_path / "segments.parquet", rewards={"ep01": 1.0}, advantages={"ep01": 0.5}
    )
    tbl = pq.read_table(out_pq)
    assert tbl.num_rows == 2
    assert tbl.column("segment_id").to_pylist() == [0, 1]
    assert tbl.column("reward").to_pylist() == [1.0, 1.0]
