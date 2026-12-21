"""Token-in/token-out (TITO) trajectory segment validation, Tunix extraction, SSE parsing, and Parquet export."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,199}$")
_SEG_SUFFIX_RE = re.compile(r"^(?P<episode>.+)__seg_(?P<seg>\d+)$")


def parse_session_id(session_id: str) -> tuple[str, int]:
    """Validate `session_id` (rejecting path traversal) and split `{episode_id}__seg_{segment_id}`."""
    clean = session_id.strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean or not SAFE_SESSION_ID_RE.match(clean):
        raise ValueError(f"Invalid session_id: {session_id!r}")
    match = _SEG_SUFFIX_RE.match(clean)
    if match:
        return match.group("episode"), int(match.group("seg"))
    return clean, 0


def sanitize_openai_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize optional OpenAI client fields for strict Tunix `openai_wire` validation."""
    out = dict(payload)
    out.pop("reasoning", None)
    if not out.get("stream"):
        out.pop("stream_options", None)
    if out.get("reasoning_effort") is None:
        out.pop("reasoning_effort", None)
    return out


def validate_segment(segment: Mapping[str, Any]) -> dict[str, Any]:
    """Fail-closed validation of a finalized TITO trajectory segment."""
    episode_id = str(segment["episode_id"]).strip()
    session_id = str(segment["session_id"]).strip()
    segment_id = int(segment["segment_id"])
    if not episode_id or not session_id or segment_id < 0:
        raise ValueError(f"Invalid segment identifiers: {episode_id!r}, {session_id!r}, {segment_id}")

    prompt_ids = [int(x) for x in segment.get("prompt_ids", ())]
    output_ids = [int(x) for x in segment.get("output_ids", ())]
    loss_mask = [int(x) for x in segment.get("loss_mask", ())]
    behavior_logprobs = [float(x) for x in segment.get("behavior_logprobs", ())]

    n = len(output_ids)
    if len(loss_mask) != n or len(behavior_logprobs) != n:
        raise ValueError(
            f"TITO length mismatch for {session_id}: out={n}, mask={len(loss_mask)}, lp={len(behavior_logprobs)}"
        )
    if any(v not in (0, 1) for v in loss_mask):
        raise ValueError(f"loss_mask must contain strictly 0 or 1 for {session_id}")
    if any(not math.isfinite(lp) for lp in behavior_logprobs):
        raise ValueError(f"Non-finite behavior_logprobs in {session_id}")

    out: dict[str, Any] = {
        "episode_id": episode_id,
        "segment_id": segment_id,
        "session_id": session_id,
        "prompt_ids": prompt_ids,
        "output_ids": output_ids,
        "loss_mask": loss_mask,
        "behavior_logprobs": behavior_logprobs,
    }
    meta = segment.get("metadata")
    if isinstance(meta, Mapping):
        out["metadata"] = dict(meta)
    return out


def trajectory_item_to_segment(
    item: Any,
    *,
    episode_id: str,
    segment_id: int,
    session_id: str,
) -> dict[str, Any]:
    """Extract a validated TITO segment from Tunix `OpenAISessionDriver`'s `TrajectoryItem.traj` dict."""
    traj = getattr(item, "traj", None)
    if not isinstance(traj, Mapping):
        err = getattr(item, "error_message", None) or getattr(item, "message", None) or repr(item)
        raise RuntimeError(
            f"Expected TrajectoryItem with dict .traj for {session_id}, got {type(item).__name__}: {err}"
        )

    raw_prompt = traj.get("prompt_tokens")
    raw_conv = traj.get("conversation_tokens")
    raw_mask = traj.get("conversation_masks")
    raw_lps = traj.get("old_logprobs")

    prompt_ids = [int(x) for x in np.asarray(raw_prompt, dtype=np.int64).tolist()] if raw_prompt is not None else []
    output_ids = [int(x) for x in np.asarray(raw_conv, dtype=np.int64).tolist()] if raw_conv is not None else []
    loss_mask = (
        [1 if int(x) != 0 else 0 for x in np.asarray(raw_mask, dtype=np.int64).tolist()] if raw_mask is not None else []
    )
    if raw_lps is None:
        behavior_logprobs = [0.0] * len(output_ids)
    else:
        arr_lp = np.asarray(raw_lps, dtype=np.float64)
        behavior_logprobs = [0.0 if loss_mask[i] == 0 else float(arr_lp[i]) for i in range(len(output_ids))]

    item_meta = getattr(item, "metadata", None) or {}
    sess_metrics = traj.get("session_metrics") or {}
    meta: dict[str, Any] = {
        "status": str(traj.get("status", "UNKNOWN")),
        "tito_prefix_hit_rate": float(sess_metrics.get("tito_prefix_hit_rate", 1.0)),
        "template_thinking_preserved": bool(item_meta.get("template_thinking_preserved", True)),
        "assistant_turn_lengths": [int(x) for x in (traj.get("assistant_turn_lengths") or [])],
    }
    return validate_segment(
        {
            "episode_id": episode_id,
            "segment_id": segment_id,
            "session_id": session_id,
            "prompt_ids": prompt_ids,
            "output_ids": output_ids,
            "loss_mask": loss_mask,
            "behavior_logprobs": behavior_logprobs,
            "metadata": meta,
        }
    )


def write_segments_parquet(
    segments: list[Mapping[str, Any]],
    out_path: Path,
    *,
    policy_version: int = 0,
    rewards: Mapping[str, float] | None = None,
    advantages: Mapping[str, float] | None = None,
) -> Path:
    """Write validated TITO trajectory segments to an Apache Arrow Parquet file."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    validated = [validate_segment(s) for s in segments]
    r_map, a_map = rewards or {}, advantages or {}
    schema = pa.schema(
        [
            ("episode_id", pa.string()),
            ("segment_id", pa.int32()),
            ("session_id", pa.string()),
            ("prompt_ids", pa.list_(pa.int32())),
            ("output_ids", pa.list_(pa.int32())),
            ("loss_mask", pa.list_(pa.int8())),
            ("behavior_logprobs", pa.list_(pa.float32())),
            ("policy_version", pa.int32()),
            ("reward", pa.float32()),
            ("advantage", pa.float32()),
            ("metadata_json", pa.string()),
        ]
    )
    rows = {
        "episode_id": [s["episode_id"] for s in validated],
        "segment_id": [int(s["segment_id"]) for s in validated],
        "session_id": [s["session_id"] for s in validated],
        "prompt_ids": [s["prompt_ids"] for s in validated],
        "output_ids": [s["output_ids"] for s in validated],
        "loss_mask": [s["loss_mask"] for s in validated],
        "behavior_logprobs": [s["behavior_logprobs"] for s in validated],
        "policy_version": [int(policy_version)] * len(validated),
        "reward": [float(r_map.get(s["episode_id"], 0.0)) for s in validated],
        "advantage": [float(a_map.get(s["episode_id"], 0.0)) for s in validated],
        "metadata_json": [json.dumps(s.get("metadata") or {}, sort_keys=True) for s in validated],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(rows, schema=schema), out_path)
    return out_path


def parse_sse_assistant_message(raw_sse: str) -> dict[str, Any]:
    """Reassemble an OpenAI assistant message (`content`, `reasoning_content`, `tool_calls`) from SSE."""
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_map: dict[int, dict[str, Any]] = {}
    saw_done = False
    for line in raw_sse.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            saw_done = True
            continue
        chunk = json.loads(data)
        for ch in chunk.get("choices") or []:
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content_parts.append(str(delta["content"]))
            if delta.get("reasoning_content"):
                reasoning_parts.append(str(delta["reasoning_content"]))
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                entry = tc_map.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    entry["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if fn.get("name"):
                    entry["function"]["name"] += str(fn["name"])
                if fn.get("arguments"):
                    entry["function"]["arguments"] += str(fn["arguments"])
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts) or None}
    if reasoning_parts:
        msg["reasoning_content"] = "".join(reasoning_parts)
    if tc_map:
        msg["tool_calls"] = [tc_map[k] for k in sorted(tc_map)]
    return {"message": msg, "saw_done": saw_done}
