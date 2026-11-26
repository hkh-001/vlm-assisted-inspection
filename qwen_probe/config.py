"""Configuration and input validation for the T1-A interface probe."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlsplit, urlunsplit

TEXT_PREFLIGHT_PROMPT = "请只回复：接口测试成功"
DEFAULT_PROMPT_PATH = Path("prompts/interface_v0.txt")

_MIME_BY_SUFFIX = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}


class ConfigError(Exception):
    """Raised when the local configuration is invalid."""


@dataclass
class ImageInput:
    path: Path
    display_path: str
    data: bytes
    mime: str
    sha256: str


@dataclass
class Config:
    mode: str
    api_base: str
    api_key: str = field(repr=False)
    model_id: str
    model_id_source: str
    out_dir: Path
    temperature: float
    timeout_s: float
    max_attempts: int
    max_tokens: Optional[int]
    max_image_mb: float
    image: Optional[ImageInput]
    prompt_text: str
    prompt_path: Optional[Path]
    prompt_display_path: Optional[str]
    prompt_sha256: str
    prompt_version: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def display_path(path: Path, cwd: Path) -> str:
    try:
        return str(path.resolve().relative_to(cwd.resolve()))
    except ValueError:
        return str(path.resolve())


def api_base_public(api_base: str) -> Dict[str, Any]:
    """Return a log-safe description of the endpoint without path/query secrets."""

    parts = urlsplit(api_base)
    try:
        port = parts.port
    except ValueError:
        port = None
    return {
        "scheme": parts.scheme,
        "host": parts.hostname,
        "port": port,
        "path_present": bool(parts.path and parts.path != "/"),
        "query_present": bool(parts.query),
    }


def _validate_api_base(raw: str, confirmed_http_base: str = "") -> str:
    value = raw.strip()
    if not value:
        raise ConfigError("CM_API_BASE 未设置")
    parts = urlsplit(value)
    if parts.scheme not in ("https", "http"):
        raise ConfigError("CM_API_BASE 必须是 http(s) 地址")
    if not parts.hostname:
        raise ConfigError("CM_API_BASE 缺少主机名")
    if parts.username or parts.password:
        raise ConfigError("CM_API_BASE 不得包含用户名或密码")
    if parts.query or parts.fragment:
        raise ConfigError("CM_API_BASE 不得包含 query 或 fragment")

    host = (parts.hostname or "").lower()
    if (
        parts.scheme != "https"
        and host not in ("localhost", "127.0.0.1", "::1")
        and value.rstrip("/") != confirmed_http_base.rstrip("/")
    ):
        raise ConfigError(
            "拒绝通过非 HTTPS 连接发送密钥；如平台仅支持 HTTP，请先书面确认"
        )

    path = parts.path.rstrip("/")
    if path.endswith("/chat/completions"):
        raise ConfigError(
            "CM_API_BASE 应填写 API 根地址（通常以 /v1 结尾），"
            "不要包含 /chat/completions"
        )
    if not path:
        # Keep a bare host valid; OpenAI-compatible clients will append /v1 paths.
        path = ""
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _load_image(raw_path: str, max_image_mb: float, cwd: Path) -> ImageInput:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = cwd / path
    path = path.resolve()

    if not path.exists():
        raise ConfigError(f"图片不存在：{path}")
    if not path.is_file():
        raise ConfigError(f"图片不是普通文件：{path}")

    suffix = path.suffix.lower()
    if suffix not in _MIME_BY_SUFFIX:
        raise ConfigError("仅支持 JPEG/PNG 图片（.jpg/.jpeg/.png）")

    size = path.stat().st_size
    if size <= 0:
        raise ConfigError("图片为空文件")
    if size > int(max_image_mb * 1024 * 1024):
        raise ConfigError(
            f"图片大小 {size} 字节超过限制 {max_image_mb} MB；T1-A 不自动压缩"
        )

    data = path.read_bytes()
    return ImageInput(
        path=path,
        display_path=display_path(path, cwd),
        data=data,
        mime=_MIME_BY_SUFFIX[suffix],
        sha256=hashlib.sha256(data).hexdigest(),
    )


def _load_prompt(raw_path: str, cwd: Path) -> tuple:
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = cwd / path
    path = path.resolve()

    if not path.exists() or not path.is_file():
        raise ConfigError(f"提示词文件不存在：{path}")

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ConfigError("提示词文件为空")

    return (
        text,
        path,
        display_path(path, cwd),
        hashlib.sha256(text.encode("utf-8")).hexdigest(),
        path.stem,
    )


def default_out_dir(mode: str, cwd: Path) -> Path:
    runs_dir = cwd / "runs"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = runs_dir / f"{stamp}_{mode}"
    candidate = base
    counter = 2
    while candidate.exists():
        candidate = runs_dir / f"{stamp}_{mode}_{counter:02d}"
        counter += 1
    return candidate


def _validate_number(name: str, value: float, low: float, high: float) -> float:
    if value < low or value > high:
        raise ConfigError(f"{name} 必须在 [{low}, {high}] 范围内")
    return value


def build_config(args: Any, environ: Mapping[str, str], cwd: Optional[Path] = None) -> Config:
    """Build and validate a Config from CLI args and environment variables.

    The API key is read only from the environment. It is never accepted as a
    command-line argument and is never written by this module.
    """

    cwd = (cwd or Path.cwd()).resolve()
    use_text = bool(getattr(args, "text", False))
    image_arg = getattr(args, "image", None)

    if use_text and image_arg:
        raise ConfigError("--text 与 --image 不能同时使用")
    if not use_text and not image_arg:
        raise ConfigError("必须提供 --image 或 --text 之一")

    mode = "text" if use_text else "image"

    env_base = (environ.get("CM_API_BASE") or "").strip()
    env_key = (environ.get("CM_API_KEY") or "").strip()
    env_model = (environ.get("CM_MODEL_ID") or "").strip()
    cli_model = (getattr(args, "model", None) or "").strip() or None

    if not env_base:
        raise ConfigError("CM_API_BASE 未设置")
    if not env_key:
        raise ConfigError("CM_API_KEY 未设置（请使用 read -s 安全输入）")

    if cli_model and env_model and cli_model != env_model:
        raise ConfigError(
            "CLI --model 与环境变量 CM_MODEL_ID 不一致；"
            "请先确认书面模型 ID，程序不会自动覆盖任何一方"
        )

    if cli_model and env_model:
        model_id = cli_model
        model_id_source = "cli+env"
    elif cli_model:
        model_id = cli_model
        model_id_source = "cli"
    elif env_model:
        model_id = env_model
        model_id_source = "env"
    else:
        raise ConfigError("CM_MODEL_ID 未设置，且未提供 --model")

    api_base = _validate_api_base(env_base, environ.get("CM_CONFIRMED_HTTP_BASE", ""))

    temperature = float(getattr(args, "temperature", 0.0))
    timeout_s = float(getattr(args, "timeout", 120.0))
    max_attempts = int(getattr(args, "max_attempts", 1))
    max_tokens_raw = getattr(args, "max_tokens", None)
    max_image_mb = float(getattr(args, "max_image_mb", 10.0))

    _validate_number("temperature", temperature, 0.0, 2.0)
    _validate_number("timeout", timeout_s, 1.0, 600.0)
    _validate_number("max_image_mb", max_image_mb, 0.01, 100.0)

    if max_attempts < 1 or max_attempts > 10:
        raise ConfigError("max_attempts 必须在 [1, 10] 范围内")

    if max_tokens_raw is None:
        max_tokens = None
    else:
        max_tokens = int(max_tokens_raw)
        if max_tokens <= 0 or max_tokens > 100000:
            raise ConfigError("max_tokens 必须在 (0, 100000] 范围内")

    out_raw = getattr(args, "out", None)
    if out_raw:
        out_dir = Path(out_raw).expanduser()
        if not out_dir.is_absolute():
            out_dir = cwd / out_dir
    else:
        out_dir = default_out_dir(mode, cwd)
    out_dir = out_dir.resolve()

    if out_dir.exists():
        raise ConfigError(f"输出目录已存在，拒绝覆盖：{out_dir}")

    image: Optional[ImageInput] = None
    prompt_text = ""
    prompt_path: Optional[Path] = None
    prompt_display: Optional[str] = None
    prompt_sha256 = ""
    prompt_version = ""

    if mode == "image":
        image = _load_image(str(image_arg), max_image_mb, cwd)
        prompt_raw = getattr(args, "prompt", None) or str(DEFAULT_PROMPT_PATH)
        (
            prompt_text,
            prompt_path,
            prompt_display,
            prompt_sha256,
            prompt_version,
        ) = _load_prompt(str(prompt_raw), cwd)
    else:
        if getattr(args, "prompt", None):
            raise ConfigError("--text 模式使用固定预检提示词，不接受 --prompt")
        prompt_text = TEXT_PREFLIGHT_PROMPT
        prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
        prompt_version = "text_preflight_v0"

    return Config(
        mode=mode,
        api_base=api_base,
        api_key=env_key,
        model_id=model_id,
        model_id_source=model_id_source,
        out_dir=out_dir,
        temperature=temperature,
        timeout_s=timeout_s,
        max_attempts=max_attempts,
        max_tokens=max_tokens,
        max_image_mb=max_image_mb,
        image=image,
        prompt_text=prompt_text,
        prompt_path=prompt_path,
        prompt_display_path=prompt_display,
        prompt_sha256=prompt_sha256,
        prompt_version=prompt_version,
    )
