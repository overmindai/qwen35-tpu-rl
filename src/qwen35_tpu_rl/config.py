"""Configuration loader with ${VAR:-default} expansion and private-interface IP helper."""

from __future__ import annotations

import os
import re
import socket
from pathlib import Path
from typing import Any

import yaml

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "v6e_qwen35_9b.yaml"


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), value)
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    return value


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML config and expand `${ENV:-default}` placeholders."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Expected mapping in config file {cfg_path}")
    return _expand_env(raw)


def xla_cache_uri(config: dict[str, Any], subdir: str) -> str:
    """Return `<xla_cache_uri>/<subdir>` with normalized slashes."""
    base = str(config["paths"]["xla_cache_uri"]).rstrip("/")
    return f"{base}/{subdir.strip('/')}"


def detect_private_ip() -> str:
    """Best-effort detection of the VM's primary non-loopback private IPv4 address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and ip != "0.0.0.0":
                return str(ip)
    except OSError:
        pass
    return "127.0.0.1"
