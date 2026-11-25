"""Command-line entry point for the T1-A single-image / text probe."""

from __future__ import annotations

import argparse
import os
import sys
from typing import Optional, Sequence

from . import __version__, runner
from .config import ConfigError, build_config
from .redaction import redact_text
from .transport import OpenAITransport


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m qwen_probe.cli",
        description=(
            "Minimal Qwen/OpenAI-compatible interface probe. "
            "T1-A supports one image or one text preflight per run. "
            "No batch mode and no formal evaluation."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="single JPEG/PNG image to send")
    source.add_argument(
        "--text",
        action="store_true",
        help="text-only preflight; uses the fixed prompt '请只回复：接口测试成功'",
    )

    parser.add_argument(
        "--prompt",
        help="prompt file for image mode (default: prompts/interface_v0.txt)",
    )
    parser.add_argument(
        "--out",
        help="run output directory (must not exist; default: runs/<UTC>_<mode>)",
    )
    parser.add_argument(
        "--model",
        help="model ID override; if it conflicts with CM_MODEL_ID, the run stops",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--max-attempts",
        type=int,
        default=1,
        help="client call attempts (default 1; 1 disables retries)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="only send when the platform confirms support",
    )
    parser.add_argument("--max-image-mb", type=float, default=10.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = build_config(args, os.environ)
    except ConfigError as exc:
        print(f"CONFIG_ERROR: {exc}", file=sys.stderr)
        return 4

    try:
        transport = OpenAITransport(
            api_base=config.api_base,
            api_key=config.api_key,
            timeout_s=config.timeout_s,
        )
        result = runner.run(config, transport)
    except ConfigError as exc:
        print(f"CONFIG_ERROR: {exc}", file=sys.stderr)
        return 4
    except Exception as exc:  # noqa: BLE001 - no traceback with possible secrets
        message, _ = redact_text(str(exc), [config.api_key])
        print(f"ERROR: {type(exc).__name__}: {message}", file=sys.stderr)
        return 2

    print(f"mode: {config.mode}")
    print(f"out_dir: {result.out_dir}")
    if result.simulation:
        print(f"network_ok (SIMULATED BRANCH ONLY): {result.network_ok}")
    else:
        print(f"network_ok: {result.network_ok}")
    print(f"parse_ok: {result.parse_ok}")
    print(f"content_review: {result.content_review_status} (human review required)")
    print(f"client_call_attempts: {result.client_call_attempts}")
    print(f"simulation: {result.simulation}")
    print(f"exit_code: {result.exit_code}")
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
