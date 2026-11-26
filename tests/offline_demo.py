"""Offline-only demo that writes a clearly marked simulated run directory.

This script never imports or constructs a real OpenAI client. It is for
reviewing the artifact format and the three status fields.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_probe import runner
from qwen_probe.config import build_config
from qwen_probe.transport import TransportResponse
from tests.fake_transport import FakeTransport

FAKE_KEY = "sk-test-OFFLINE-DEMO-NOT-REAL"


def unique_out_dir() -> Path:
    runs = ROOT / "runs" / "_offline_selftest"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = runs / f"{stamp}_pid{os.getpid()}"
    candidate = base
    counter = 2
    while candidate.exists():
        candidate = runs / f"{stamp}_pid{os.getpid()}_{counter:02d}"
        counter += 1
    return candidate


def main() -> int:
    image_payload = "data:image/png;base64," + base64.b64encode(
        b"offline-demo-image-payload-" * 4
    ).decode("ascii")
    content = json.dumps(
        {
            "is_anomaly": None,
            "anomaly_types": [],
            "description": (
                "离线模拟：无足够业务依据，不强行判断正常/异常；"
                f"回显图片 {image_payload}"
            ),
            "location": None,
            "uncertain": True,
        },
        ensure_ascii=False,
    )
    fake_response = TransportResponse(
        raw={
            "id": "chatcmpl-offline-demo",
            "object": "chat.completion",
            "choices": [{"message": {"content": content}}],
            "api_key": FAKE_KEY,
            "echo_image": image_payload,
            "request_id": f"req-{FAKE_KEY}",
            "usage": {"echo": FAKE_KEY},
        },
        content=content,
        request_id=f"req-{FAKE_KEY}",
        completion_id="chatcmpl-offline-demo",
        usage={"echo": FAKE_KEY},
    )

    out_dir = unique_out_dir()
    args = SimpleNamespace(
        image=str(ROOT / "tests" / "fixtures" / "tiny.png"),
        text=False,
        prompt=None,
        out=str(out_dir),
        model="offline-demo-model",
        temperature=0.0,
        timeout=1.0,
        max_attempts=1,
        max_tokens=None,
        max_image_mb=1.0,
    )
    env = {
        "CM_API_BASE": "https://example.invalid/v1",
        "CM_API_KEY": FAKE_KEY,
        "CM_MODEL_ID": "offline-demo-model",
    }
    config = build_config(args, env, cwd=ROOT)
    transport = FakeTransport([fake_response])
    result = runner.run(config, transport, sleep_fn=lambda _: None, cwd=ROOT)

    print("OFFLINE SIMULATED DEMO - no real network; not a Qwen result")
    print(f"out_dir: {result.out_dir}")
    print(f"network_ok (simulated branch): {result.network_ok}")
    print(f"parse_ok: {result.parse_ok}")
    print("content_review: pending")
    print(f"client_call_attempts: {result.client_call_attempts}")
    print(f"exit_code: {result.exit_code}")
    return 0 if result.exit_code == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
