#!/usr/bin/env bash
# Parameterized TPU v6e-8 container bootstrap for Qwen/Qwen3.5-9B on MaxText + Tunix + vLLM/tpu-inference + Tokamax.
#
# Usage:
#   TPU_XLA_CACHE_URI=gs://<your-regional-bucket>/xla-cache/v6e-qwen35-9b \
#     ./scripts/setup_tpu_vm.sh /path/to/qwen35-tpu-rl
#
# Note: Provision your TPU v6e-8 VM on runtime `v2-alpha-tpuv6e` WITHOUT Shielded Secure Boot;
# Secure Boot enables Linux integrity lockdown and blocks vbar_control_agent PCI BAR mmap (EPERM).
set -euo pipefail

REPO_DIR="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG_PATH="${REPO_DIR}/configs/v6e_qwen35_9b.yaml"
CONTAINER_NAME="${CONTAINER_NAME:-qwen35-tpu-rl}"

read -r IMAGE_URI XLA_CACHE_URI MAXTEXT_SHA TUNIX_SHA TPU_INF_SHA VLLM_SHA TOKAMAX_VER < <(
  python3 - "$CONFIG_PATH" <<'PY'
import os, re, sys
raw = open(sys.argv[1], encoding="utf-8").read()
env_re = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
raw = env_re.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), raw)

def grab(key: str) -> str:
    m = re.search(rf"^\s*{re.escape(key)}:\s*[\"']?([^\"'\n#]+?)[\"']?\s*(?:#.*)?$", raw, re.M)
    if not m:
        raise SystemExit(f"Missing {key} in {sys.argv[1]}")
    return m.group(1).strip()

print(
    grab("container_image"),
    grab("xla_cache_uri").rstrip("/"),
    grab("maxtext_sha"),
    grab("tunix_sha"),
    grab("tpu_inference_sha"),
    grab("vllm_sha"),
    grab("tokamax_version"),
)
PY
)

JAX_XLA_URI="${XLA_CACHE_URI}/jax"
VLLM_XLA_URI="${XLA_CACHE_URI}/vllm"

DOCKER="docker"
if ! docker info >/dev/null 2>&1; then
  DOCKER="sudo docker"
fi

echo "[setup] Pulling prebuilt MaxText post-training image: ${IMAGE_URI}"
$DOCKER pull "$IMAGE_URI"

echo "[setup] Launching container ${CONTAINER_NAME}..."
$DOCKER rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

$DOCKER run -d \
  --name "$CONTAINER_NAME" \
  --privileged \
  --net=host \
  --ipc=host \
  --ulimit memlock=-1:-1 \
  -v /dev/shm:/dev/shm \
  -v /tmp:/tmp \
  -v "${REPO_DIR}:/workspace/qwen35-tpu-rl" \
  -e JAX_COMPILATION_CACHE_DIR="${JAX_XLA_URI}" \
  -e VLLM_XLA_CACHE_PATH="${VLLM_XLA_URI}" \
  -e TPU_XLA_CACHE_URI="${XLA_CACHE_URI}" \
  -e JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0 \
  -e JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1.0 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_ENABLE_V1_MULTIPROCESSING=0 \
  -e PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=upb \
  -e NEW_MODEL_DESIGN=1 \
  -e SKIP_JAX_PRECOMPILE=1 \
  -e PYTHONPATH="/opt/maxtext-overlay/src:/opt/maxtext-overlay/src/maxtext/integration/vllm:/opt/tunix-overlay:/opt/tpu-inference-overlay:/opt/vllm-overlay:/workspace/qwen35-tpu-rl/src:/deps/src" \
  "$IMAGE_URI" \
  sleep infinity

echo "[setup] Overlaying matched maxtext@${MAXTEXT_SHA}, tunix@${TUNIX_SHA}, tpu-inference@${TPU_INF_SHA}, vllm@${VLLM_SHA}, tokamax==${TOKAMAX_VER}..."
$DOCKER exec "$CONTAINER_NAME" bash -lc "
  set -euo pipefail
  mkdir -p /opt/maxtext-overlay /opt/tunix-overlay /opt/tpu-inference-overlay /opt/vllm-overlay
  curl -fsSL --retry 3 https://github.com/AI-Hypercomputer/maxtext/archive/${MAXTEXT_SHA}.tar.gz \
    | tar -xz --strip-components=1 -C /opt/maxtext-overlay
  curl -fsSL --retry 3 https://github.com/google/tunix/archive/${TUNIX_SHA}.tar.gz \
    | tar -xz --strip-components=1 -C /opt/tunix-overlay
  curl -fsSL --retry 3 https://github.com/vllm-project/tpu-inference/archive/${TPU_INF_SHA}.tar.gz \
    | tar -xz --strip-components=1 -C /opt/tpu-inference-overlay
  curl -fsSL --retry 3 https://github.com/vllm-project/vllm/archive/${VLLM_SHA}.tar.gz \
    | tar -xz --strip-components=1 -C /opt/vllm-overlay
  pip install --no-cache-dir --no-deps tokamax==${TOKAMAX_VER}
  python3 -c 'import httpx' >/dev/null 2>&1 || pip install --no-cache-dir httpx==0.28.1
  python3 -c 'import aiohttp' >/dev/null 2>&1 || pip install --no-cache-dir 'aiohttp>=3.10'
  python3 -c 'import pyarrow' >/dev/null 2>&1 || pip install --no-cache-dir pyarrow==19.0.1
  python3 - <<'PY'
import pathlib, sysconfig
purelib = pathlib.Path(sysconfig.get_path('purelib'))
pth = purelib / 'aa_qwen35_tpu_rl_overlays.pth'
paths = [
    '/opt/maxtext-overlay/src',
    '/opt/maxtext-overlay/src/maxtext/integration/vllm',
    '/opt/tunix-overlay',
    '/opt/tpu-inference-overlay',
    '/opt/vllm-overlay',
    '/workspace/qwen35-tpu-rl/src',
]
pth.write_text(f'import sys; sys.path[:0] = {paths!r}\n', encoding='utf-8')
print('Wrote overlay .pth:', pth)
PY
  python3 -c '
import jax, maxtext, tunix, tpu_inference, vllm, maxtext_vllm_adapter
from maxtext.integration.vllm import maxtext_vllm_rollout
from tunix.rl.rollout import openai_server, openai_wire
import qwen35_tpu_rl
assert hasattr(openai_wire.OpenAIServerMode, \"STATELESS_EVAL\"), \"Missing STATELESS_EVAL enum\"
assert maxtext.__file__.startswith(\"/opt/maxtext-overlay/src\"), maxtext.__file__
assert tunix.__file__.startswith(\"/opt/tunix-overlay/tunix\"), tunix.__file__
assert tpu_inference.__file__.startswith(\"/opt/tpu-inference-overlay\"), tpu_inference.__file__
assert vllm.__file__.startswith(\"/opt/vllm-overlay\"), vllm.__file__
devs = jax.devices()
print(\"JAX devices:\", len(devs), devs[0].device_kind if devs else \"NONE\")
assert len(devs) == 8, f\"Expected 8 TPU chips, got {len(devs)}\"
print(\"Stack verified:\", maxtext_vllm_rollout.MaxTextVllmRollout.__name__, openai_server.OpenAIRolloutServer.__name__)
'
"
echo "[setup] Container ${CONTAINER_NAME} ready."
