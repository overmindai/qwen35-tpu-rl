"""Generic dual-mode OpenAI HTTP TITO bridge over Tunix OpenAIRolloutServer (RL_SESSION + STATELESS_EVAL).

Routes supported:
  - POST /w/{session_id}/v1/chat/completions  -> Tunix RL_SESSION (records TITO token IDs, masks, logprobs)
  - POST /v1/chat/completions                 -> Tunix STATELESS_EVAL (non-recording eval / context compaction)
  - POST|GET /finalize/{session_id}           -> closes session driver and returns validated TrajectorySegment JSON
  - GET /healthz, GET /v1/models, GET /w/{session_id}/v1/models
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx
import numpy as np

from qwen35_tpu_rl.schemas import (
    parse_session_id,
    sanitize_openai_payload,
    trajectory_item_to_segment,
)


@dataclass(frozen=True)
class UpstreamResponse:
    """Raw HTTP response returned by a bridge backend (JSON or text/event-stream SSE)."""

    status: int
    content_type: str
    body: bytes


class RolloutBridgeBackend(Protocol):
    """Backend protocol separating HTTP routing from live Tunix/JAX so tests run offline on CPU."""

    @property
    def model_id(self) -> str: ...

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def chat_eval(self, payload: dict[str, Any]) -> UpstreamResponse: ...

    async def chat_session(self, session_id: str, payload: dict[str, Any]) -> UpstreamResponse: ...

    async def finalize_session(self, session_id: str, episode_id: str, segment_id: int) -> dict[str, Any]: ...


class MaxTextRolloutAsyncSampler:
    """Adapts `MaxTextVllmRollout` to Tunix's async `Sampler` interface with context-length clamping."""

    def __init__(self, rollout: Any, base_rollout_cfg: Any) -> None:
        self._rollout = rollout
        self._base_cfg = base_rollout_cfg

    @property
    def supports_stop_strings(self) -> bool:
        return True

    @property
    def supports_sampling_overrides(self) -> bool:
        return True

    @property
    def routed_experts_excludes_last_token(self) -> bool:
        return False

    @property
    def routed_experts_shape(self) -> tuple[int, int] | None:
        return None

    def release_route(self, route_key: str) -> None:
        del route_key

    async def sample(self, sampling_requests: Any) -> Any:
        from tunix.rl.rollout import sampler as sampler_lib

        single = not isinstance(sampling_requests, Sequence)
        reqs = [sampling_requests] if single else list(sampling_requests)

        def _run_one(req: Any) -> Any:
            req_max = int(req.max_tokens or self._base_cfg.max_tokens_to_generate)
            kv_cap = int(getattr(self._base_cfg, "kv_cache_size", 32768) or 32768)
            if not isinstance(req.prompt, str):
                ids_list = [int(x) for x in req.prompt]
                if len(ids_list) < kv_cap:
                    req_max = max(1, min(req_max, kv_cap - len(ids_list)))
            else:
                ids_list = []
            cfg = dataclasses.replace(
                self._base_cfg,
                max_tokens_to_generate=req_max,
                temperature=float(self._base_cfg.temperature if req.temperature is None else req.temperature),
                top_p=float(self._base_cfg.top_p if req.top_p is None else req.top_p),
                return_logprobs=True,
            )
            extra: dict[str, Any] = {}
            if req.stop:
                extra["stop"] = list(req.stop)
                extra["include_stop_str_in_output"] = True
            if isinstance(req.prompt, str):
                out = self._rollout.generate([req.prompt], rollout_config=cfg, **extra)
                p_ids = np.zeros(0, dtype=np.int32)
            else:
                out = self._rollout.generate(None, rollout_config=cfg, prompt_token_ids=[ids_list], **extra)
                p_ids = np.asarray(ids_list, dtype=np.int32)
            toks = np.asarray(out.tokens[0], dtype=np.int32)
            lps = (
                np.asarray(out.logprobs[0], dtype=np.float32)
                if out.logprobs
                else np.zeros(toks.shape, dtype=np.float32)
            )
            finish = "length" if len(toks) >= cfg.max_tokens_to_generate else "stop"
            return sampler_lib.SamplingResponse(
                text=str(out.text[0]),
                prompt_token_ids=p_ids,
                token_ids=toks,
                logprobs=lps,
                finish_reason=finish,
            )

        res = list(await asyncio.gather(*(asyncio.to_thread(_run_one, r) for r in reqs)))
        return res[0] if single else res


@dataclass
class _LiveSession:
    session_id: str
    base_url: str
    api_key: str
    finalize_event: asyncio.Event
    driver_task: asyncio.Task[Any]
    finalized_segment: dict[str, Any] | None = None


class TunixDualModeBackend:
    """Wraps one `MaxTextVllmRollout` with paired internal Tunix `RL_SESSION` + `STATELESS_EVAL` servers."""

    def __init__(
        self,
        *,
        rollout: Any,
        tokenizer: Any,
        rollout_cfg: Any,
        model_id: str,
        max_prompt_length: int = 32512,
        kv_cache_size: int = 32768,
        max_tokens_to_generate: int = 2048,
        max_turns: int = 64,
        worker_id: str = "tpu-w0",
    ) -> None:
        self._rollout = rollout
        self._tokenizer = tokenizer
        self._rollout_cfg = rollout_cfg
        self._model_id = model_id
        self._max_prompt_length = max_prompt_length
        self._kv_cache_size = kv_cache_size
        self._max_tokens = max_tokens_to_generate
        self._max_turns = max_turns
        self._worker_id = worker_id
        self._rl_server: Any = None
        self._eval_server: Any = None
        self._renderer: Any = None
        self._async_sampler: Any = None
        self._client: httpx.AsyncClient | None = None
        self._sessions: dict[str, _LiveSession] = {}
        self._session_locks: dict[str, asyncio.Lock] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    async def start(self) -> None:
        from tunix.rl.rollout import openai_renderer, openai_server, openai_types, openai_wire

        m_profile = openai_types.resolve_model_profile(model_name=self._model_id)
        self._renderer = openai_renderer.HfJinjaChatRenderer(
            self._tokenizer, profile=m_profile, preserve_reasoning_on_stripping_template=False
        )
        eval_renderer = openai_renderer.HfJinjaChatRenderer(
            self._tokenizer, profile=m_profile, preserve_reasoning_on_stripping_template=True
        )
        self._async_sampler = MaxTextRolloutAsyncSampler(self._rollout, self._rollout_cfg)
        rl_cfg = openai_wire.OpenAIServerConfig(
            mode=openai_wire.OpenAIServerMode.RL_SESSION,
            bind_host="127.0.0.1",
            bind_port=0,
            served_model_name=self._model_id,
            runner_name="tito-bridge-rl",
            max_turns=self._max_turns,
        )
        eval_cfg = openai_wire.OpenAIServerConfig(
            mode=openai_wire.OpenAIServerMode.STATELESS_EVAL,
            bind_host="127.0.0.1",
            bind_port=0,
            served_model_name=self._model_id,
            runner_name="tito-bridge-eval",
        )
        self._rl_server = openai_server.OpenAIRolloutServer(
            config=rl_cfg, worker_id=self._worker_id, renderer=self._renderer
        )
        self._eval_server = openai_server.OpenAIRolloutServer(
            config=eval_cfg,
            worker_id=f"{self._worker_id}-eval",
            renderer=eval_renderer,
            sampler=self._async_sampler,
            max_model_len=self._kv_cache_size,
            default_max_tokens=self._max_tokens,
        )
        await self._rl_server.start()
        await self._eval_server.start()
        self._client = httpx.AsyncClient(timeout=180.0)

    async def stop(self) -> None:
        for sess in list(self._sessions.values()):
            sess.finalize_event.set()
            if not sess.driver_task.done():
                sess.driver_task.cancel()
        if self._client is not None:
            await self._client.aclose()
        if self._eval_server is not None:
            await self._eval_server.stop()
        if self._rl_server is not None:
            await self._rl_server.stop()

    async def _ensure_session(self, session_id: str) -> _LiveSession:
        if session_id in self._sessions:
            return self._sessions[session_id]
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            if session_id in self._sessions:
                return self._sessions[session_id]
            from tunix.common import configs as common_configs
            from tunix.rl.common import datatypes
            from tunix.rl.rollout import openai_session_driver, session_runner

            loop = asyncio.get_running_loop()
            ready_fut: asyncio.Future[tuple[str, str]] = loop.create_future()
            finalize_ev = asyncio.Event()

            class _WaitRunner:
                async def run(
                    self,
                    *,
                    request: datatypes.RolloutRequest,
                    endpoint: session_runner.SessionEndpoint,
                    episode_timeout_s: float,
                    teardown_timeout_s: float,
                ) -> session_runner.SessionOutcome:
                    del request, episode_timeout_s, teardown_timeout_s
                    if not ready_fut.done():
                        ready_fut.set_result((endpoint.base_url.rstrip("/"), endpoint.api_key))
                    await finalize_ev.wait()
                    endpoint.end_generation()
                    return session_runner.SessionOutcome(
                        exit_reason=session_runner.RunnerExitReason.COMPLETED, reward=0.0
                    )

            driver = openai_session_driver.OpenAISessionDriver(
                traj_id=session_id,
                request=datatypes.RolloutRequest(prompt=session_id, prompt_id=session_id, max_turns=self._max_turns),
                sampler=self._async_sampler,
                renderer=self._renderer,
                server=self._rl_server,
                runner=_WaitRunner(),
                rollout_config=common_configs.RolloutConfig(
                    max_tokens_to_generate=self._max_tokens,
                    max_prompt_length=self._max_prompt_length,
                    kv_cache_size=self._kv_cache_size,
                    temperature=float(self._rollout_cfg.temperature),
                    top_p=float(self._rollout_cfg.top_p),
                    return_logprobs=True,
                ),
            )
            task = asyncio.create_task(driver.run_episode())
            base_url, api_key = await asyncio.wait_for(ready_fut, timeout=15.0)
            sess = _LiveSession(
                session_id=session_id,
                base_url=base_url,
                api_key=api_key,
                finalize_event=finalize_ev,
                driver_task=task,
            )
            self._sessions[session_id] = sess
            return sess

    async def chat_eval(self, payload: dict[str, Any]) -> UpstreamResponse:
        assert self._client is not None and self._eval_server is not None
        url = f"{self._eval_server.base_url.rstrip('/')}/v1/chat/completions"
        resp = await self._client.post(url, json=sanitize_openai_payload(payload))
        return UpstreamResponse(resp.status_code, resp.headers.get("content-type", "application/json"), resp.content)

    async def chat_session(self, session_id: str, payload: dict[str, Any]) -> UpstreamResponse:
        assert self._client is not None
        sess = await self._ensure_session(session_id)
        url = f"{sess.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {sess.api_key}"}
        resp = await self._client.post(url, json=sanitize_openai_payload(payload), headers=headers)
        return UpstreamResponse(resp.status_code, resp.headers.get("content-type", "application/json"), resp.content)

    async def finalize_session(self, session_id: str, episode_id: str, segment_id: int) -> dict[str, Any]:
        lock = self._session_locks.setdefault(session_id, asyncio.Lock())
        async with lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                raise KeyError(f"Unknown session_id: {session_id}")
            if sess.finalized_segment is not None:
                return sess.finalized_segment
            sess.finalize_event.set()
            item = await asyncio.wait_for(sess.driver_task, timeout=30.0)
            seg = trajectory_item_to_segment(item, episode_id=episode_id, segment_id=segment_id, session_id=session_id)
            self._sessions.pop(session_id, None)
            self._session_locks.pop(session_id, None)
            return seg


@dataclass
class BridgeMetrics:
    eval_requests: int = 0
    session_requests: int = 0
    finalized_sessions: int = 0
    segments: list[dict[str, Any]] = field(default_factory=list)


class OpenAITitoBridgeServer:
    """Private-IP HTTP frontend bridging multi-segment OpenAI agent harnesses to Tunix."""

    def __init__(
        self,
        backend: RolloutBridgeBackend,
        *,
        host: str = "127.0.0.1",
        port: int = 8008,
        max_recorded_segments: int = 1000,
    ) -> None:
        if host == "0.0.0.0":
            raise ValueError(
                "Refusing to bind OpenAITitoBridgeServer to wildcard 0.0.0.0; pass a private IP or 127.0.0.1"
            )
        self._backend = backend
        self._host = host
        self._port = port
        self._max_recorded_segments = max(0, int(max_recorded_segments))
        self._runner: Any = None
        self.bound_port: int = port
        self.metrics = BridgeMetrics()

    @property
    def base_url(self) -> str:
        return f"http://{self._host}:{self.bound_port}"

    async def start(self) -> None:
        from aiohttp import web

        await self._backend.start()
        app = web.Application(client_max_size=32 * 1024 * 1024)
        app.router.add_get("/healthz", self._handle_healthz)
        app.router.add_get("/v1/models", self._handle_models)
        app.router.add_get("/w/{session_id}/v1/models", self._handle_models)
        app.router.add_post("/v1/chat/completions", self._handle_eval_chat)
        app.router.add_post("/chat/completions", self._handle_eval_chat)
        app.router.add_post("/w/{session_id}/v1/chat/completions", self._handle_session_chat)
        app.router.add_post("/finalize/{session_id}", self._handle_finalize)
        app.router.add_get("/finalize/{session_id}", self._handle_finalize)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, host=self._host, port=self._port)
        await site.start()
        self._runner = runner
        self.bound_port = int(runner.addresses[0][1])

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
        await self._backend.stop()

    async def _handle_healthz(self, _request: Any) -> Any:
        from aiohttp import web

        return web.json_response({"status": "ok", "mode": "openai_tito_bridge", "model": self._backend.model_id})

    async def _handle_models(self, _request: Any) -> Any:
        from aiohttp import web

        return web.json_response({"object": "list", "data": [{"id": self._backend.model_id, "object": "model"}]})

    async def _handle_eval_chat(self, request: Any) -> Any:
        from aiohttp import web

        try:
            payload = await request.json()
        except (ValueError, TypeError) as exc:
            return web.json_response({"error": f"Invalid JSON payload: {exc}"}, status=400)
        if not isinstance(payload, dict):
            return web.json_response({"error": "Request body must be a JSON object"}, status=400)
        self.metrics.eval_requests += 1
        up = await self._backend.chat_eval(payload)
        return web.Response(status=up.status, body=up.body, content_type=up.content_type.split(";")[0])

    async def _handle_session_chat(self, request: Any) -> Any:
        from aiohttp import web

        sid = str(request.match_info["session_id"])
        try:
            parse_session_id(sid)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        try:
            payload = await request.json()
        except (ValueError, TypeError) as exc:
            return web.json_response({"error": f"Invalid JSON payload: {exc}"}, status=400)
        if not isinstance(payload, dict):
            return web.json_response({"error": "Request body must be a JSON object"}, status=400)
        self.metrics.session_requests += 1
        up = await self._backend.chat_session(sid, payload)
        return web.Response(status=up.status, body=up.body, content_type=up.content_type.split(";")[0])

    async def _handle_finalize(self, request: Any) -> Any:
        from aiohttp import web

        sid = str(request.match_info["session_id"])
        try:
            default_ep, default_seg = parse_session_id(sid)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        episode_id, segment_id = default_ep, default_seg
        if request.method == "POST":
            raw = await request.text()
            if raw.strip():
                try:
                    body = json.loads(raw)
                except ValueError as exc:
                    return web.json_response({"error": f"Invalid JSON payload: {exc}"}, status=400)
                if not isinstance(body, dict):
                    return web.json_response({"error": "Finalize body must be a JSON object"}, status=400)
                episode_id = str(body.get("episode_id") or episode_id)
                segment_id = int(body.get("segment_id", segment_id))
        try:
            seg = await self._backend.finalize_session(sid, episode_id, segment_id)
        except KeyError as exc:
            return web.json_response({"error": str(exc)}, status=404)
        self.metrics.finalized_sessions += 1
        if self._max_recorded_segments > 0:
            self.metrics.segments.append(seg)
            if len(self.metrics.segments) > self._max_recorded_segments:
                del self.metrics.segments[: len(self.metrics.segments) - self._max_recorded_segments]
        return web.json_response(seg)


async def run_with_bridge(
    backend: RolloutBridgeBackend,
    *,
    host: str = "127.0.0.1",
    port: int = 8008,
    fn: Callable[[OpenAITitoBridgeServer], Awaitable[Any]],
) -> Any:
    """Start `OpenAITitoBridgeServer`, invoke `fn(server)`, and stop cleanly."""
    srv = OpenAITitoBridgeServer(backend, host=host, port=port)
    await srv.start()
    try:
        return await fn(srv)
    finally:
        await srv.stop()
