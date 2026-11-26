"""Offline evidence for the T1-A security fixes.

No real network is used:
- redirect checks use httpx.MockTransport;
- redaction checks use FakeTransport;
- credentials and image payloads below are fictional.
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

import httpx

from qwen_probe import runner
from qwen_probe.config import build_config
from qwen_probe.transport import OpenAITransport, TransportError, TransportResponse
from tests.fake_transport import FakeTransport

FAKE_KEY = "sk-test-EVIDENCE-NOT-REAL-1234567890"
OTHER_KEY = "sk-other-EVIDENCE-NOT-REAL-9876543210"
IMAGE_PAYLOAD = "data:image/png;base64," + base64.b64encode(
    b"security-evidence-image-body-" * 8
).decode("ascii")
ACTUAL_BODY = base64.b64encode(
    (ROOT / "tests" / "fixtures" / "tiny.png").read_bytes()
).decode("ascii")


def redirect_check(status: int) -> None:
    counts = {}

    def handler(request):
        host = request.url.host
        counts[host] = counts.get(host, 0) + 1
        if host == "api.example":
            return httpx.Response(
                status,
                headers={"Location": "https://evil.example/steal"},
            )
        return httpx.Response(200, json={"id": "should-not-be-used"})

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
        timeout=1.0,
    ) as http_client:
        transport = OpenAITransport(
            api_base="https://api.example/v1",
            api_key=FAKE_KEY,
            timeout_s=1.0,
            http_client=http_client,
        )
        try:
            transport.create_image(
                model="test-model",
                prompt="prompt",
                image_data_url=IMAGE_PAYLOAD,
                temperature=0.0,
            )
            error_kind = "NO_ERROR"
        except TransportError as exc:
            error_kind = exc.kind

    print(
        f"redirect_{status}: api.example={counts.get('api.example', 0)} "
        f"evil.example={counts.get('evil.example', 0)} "
        f"error_kind={error_kind}"
    )
    assert counts.get("api.example") == 1
    assert counts.get("evil.example", 0) == 0
    assert error_kind == "redirect"


def redaction_check() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (
        ROOT
        / "runs"
        / "_offline_selftest"
        / f"security_evidence_{stamp}_pid{os.getpid()}"
    )
    args = SimpleNamespace(
        image=str(ROOT / "tests" / "fixtures" / "tiny.png"),
        text=False,
        prompt=None,
        out=str(out_dir),
        model="evidence-model",
        temperature=0.0,
        timeout=1.0,
        max_attempts=1,
        max_tokens=None,
        max_image_mb=1.0,
    )
    env = {
        "CM_API_BASE": "https://example.invalid/v1",
        "CM_API_KEY": FAKE_KEY,
        "CM_MODEL_ID": "evidence-model",
    }
    content = json.dumps(
        {
            "is_anomaly": None,
            "anomaly_types": [],
            "description": f"echo image {IMAGE_PAYLOAD} and {OTHER_KEY}",
            "location": None,
            "uncertain": True,
        },
        ensure_ascii=False,
    )
    response = TransportResponse(
        raw={
            "id": "chatcmpl-evidence",
            "echo_image": IMAGE_PAYLOAD,
            "api_key": OTHER_KEY,
            "request_id": f"req-{OTHER_KEY}",
            "usage": {"echo": OTHER_KEY},
            "choices": [{"message": {"content": content}}],
        },
        content=content,
        request_id=f"req-{OTHER_KEY}",
        completion_id="chatcmpl-evidence",
        usage={"echo": OTHER_KEY},
    )
    config = build_config(args, env, cwd=ROOT)
    result = runner.run(
        config,
        FakeTransport([response]),
        sleep_fn=lambda _: None,
        cwd=ROOT,
    )

    text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in out_dir.rglob("*")
        if path.is_file()
    )
    key_present = OTHER_KEY in text or FAKE_KEY in text
    image_present = IMAGE_PAYLOAD in text
    body_present = base64.b64encode(
        b"security-evidence-image-body-" * 8
    ).decode("ascii") in text
    meta = json.loads((out_dir / "run_meta.json").read_text())
    print(
        f"redaction_run: exit_code={result.exit_code} "
        f"key_present={key_present} image_present={image_present} "
        f"body_present={body_present} "
        f"redacted_image_marker={'[REDACTED_IMAGE]' in text} "
        f"redacted_marker={'[REDACTED]' in text} "
        f"run_meta_redacted={meta['redacted']} "
        f"out_dir={out_dir}"
    )
    assert result.exit_code == 0
    assert key_present is False
    assert image_present is False
    assert body_present is False
    assert "[REDACTED_IMAGE]" in text
    assert "[REDACTED]" in text
    assert meta["redacted"] is True
    return out_dir


def error_redaction_check() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (
        ROOT
        / "runs"
        / "_offline_selftest"
        / f"security_evidence_error_{stamp}_pid{os.getpid()}"
    )
    args = SimpleNamespace(
        image=str(ROOT / "tests" / "fixtures" / "tiny.png"),
        text=False,
        prompt=None,
        out=str(out_dir),
        model="evidence-model",
        temperature=0.0,
        timeout=1.0,
        max_attempts=1,
        max_tokens=None,
        max_image_mb=1.0,
    )
    env = {
        "CM_API_BASE": "https://example.invalid/v1",
        "CM_API_KEY": FAKE_KEY,
        "CM_MODEL_ID": "evidence-model",
    }
    config = build_config(args, env, cwd=ROOT)
    result = runner.run(
        config,
        FakeTransport(
            [
                TransportError(
                    "auth",
                    f"bad {OTHER_KEY} image {IMAGE_PAYLOAD}",
                    status_code=401,
                )
            ]
        ),
        sleep_fn=lambda _: None,
        cwd=ROOT,
    )

    text = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in out_dir.rglob("*")
        if path.is_file()
    )
    key_present = OTHER_KEY in text or FAKE_KEY in text
    image_present = IMAGE_PAYLOAD in text
    meta = json.loads((out_dir / "run_meta.json").read_text())
    errors_text = (out_dir / "errors.jsonl").read_text()
    error_log_redacted = '"redacted": true' in errors_text
    print(
        f"error_redaction_run: exit_code={result.exit_code} "
        f"key_present={key_present} image_present={image_present} "
        f"redacted_marker={'[REDACTED]' in text} "
        f"run_meta_redacted={meta['redacted']} "
        f"error_log_redacted={error_log_redacted} "
        f"out_dir={out_dir}"
    )
    assert result.exit_code == 2
    assert key_present is False
    assert image_present is False
    assert "[REDACTED]" in text
    assert meta["redacted"] is True
    assert '"redacted": true' in errors_text
    return out_dir


def unique_out_dir(prefix: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = ROOT / "runs" / "_offline_selftest" / f"{prefix}_{stamp}_pid{os.getpid()}"
    candidate = base
    counter = 2
    while candidate.exists():
        candidate = (
            ROOT
            / "runs"
            / "_offline_selftest"
            / f"{prefix}_{stamp}_pid{os.getpid()}_{counter:02d}"
        )
        counter += 1
    return candidate


def config_for(out_dir: Path):
    args = SimpleNamespace(
        image=str(ROOT / "tests" / "fixtures" / "tiny.png"),
        text=False,
        prompt=None,
        out=str(out_dir),
        model="evidence-model",
        temperature=0.0,
        timeout=1.0,
        max_attempts=1,
        max_tokens=None,
        max_image_mb=1.0,
    )
    env = {
        "CM_API_BASE": "https://example.invalid/v1",
        "CM_API_KEY": FAKE_KEY,
        "CM_MODEL_ID": "evidence-model",
    }
    return build_config(args, env, cwd=ROOT)


def scan_text(out_dir: Path) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in out_dir.rglob("*")
        if path.is_file()
    )


def bare_body_success_check() -> Path:
    out_dir = unique_out_dir("security_evidence_bare_success")
    content = json.dumps(
        {
            "is_anomaly": None,
            "anomaly_types": [],
            "description": f"echo bare body {ACTUAL_BODY}",
            "location": None,
            "uncertain": True,
        },
        ensure_ascii=False,
    )
    response = TransportResponse(
        raw={
            "id": "chatcmpl-bare-success",
            "echo": ACTUAL_BODY,
            "choices": [{"message": {"content": content}}],
        },
        content=content,
        request_id="req-bare-success",
        completion_id="chatcmpl-bare-success",
        usage=None,
    )
    result = runner.run(
        config_for(out_dir),
        FakeTransport([response]),
        sleep_fn=lambda _: None,
        cwd=ROOT,
    )
    text = scan_text(out_dir)
    body_present = ACTUAL_BODY in text
    meta = json.loads((out_dir / "run_meta.json").read_text())
    print(
        f"bare_body_success: exit_code={result.exit_code} "
        f"body_present={body_present} "
        f"redacted_image_marker={'[REDACTED_IMAGE]' in text} "
        f"run_meta_redacted={meta['redacted']} out_dir={out_dir}"
    )
    assert result.exit_code == 0
    assert body_present is False
    assert "[REDACTED_IMAGE]" in text
    assert meta["redacted"] is True
    return out_dir


def bare_body_error_check() -> Path:
    out_dir = unique_out_dir("security_evidence_bare_error")
    result = runner.run(
        config_for(out_dir),
        FakeTransport(
            [
                TransportError(
                    "auth",
                    f"bad image {ACTUAL_BODY}",
                    status_code=401,
                )
            ]
        ),
        sleep_fn=lambda _: None,
        cwd=ROOT,
    )
    text = scan_text(out_dir)
    body_present = ACTUAL_BODY in text
    meta = json.loads((out_dir / "run_meta.json").read_text())
    errors_text = (out_dir / "errors.jsonl").read_text()
    error_log_redacted = '"redacted": true' in errors_text
    print(
        f"bare_body_error: exit_code={result.exit_code} "
        f"body_present={body_present} "
        f"redacted_image_marker={'[REDACTED_IMAGE]' in text} "
        f"run_meta_redacted={meta['redacted']} "
        f"error_log_redacted={error_log_redacted} "
        f"out_dir={out_dir}"
    )
    assert result.exit_code == 2
    assert body_present is False
    assert "[REDACTED_IMAGE]" in text
    assert meta["redacted"] is True
    assert '"redacted": true' in errors_text
    return out_dir


def field_name_check() -> Path:
    out_dir = unique_out_dir("security_evidence_field_name")
    content = json.dumps(
        {
            "is_anomaly": False,
            "anomaly_types": [],
            "description": "field name test",
            "location": None,
            "uncertain": False,
        },
        ensure_ascii=False,
    )
    raw = {
        "id": "chatcmpl-field-name",
        f"field-{FAKE_KEY}": "value",
        "ok": "kept",
        "choices": [{"message": {"content": content}}],
    }
    response = TransportResponse(
        raw=raw,
        content=content,
        request_id="req-field-name",
        completion_id="chatcmpl-field-name",
        usage=None,
    )
    result = runner.run(
        config_for(out_dir),
        FakeTransport([response]),
        sleep_fn=lambda _: None,
        cwd=ROOT,
    )
    text = scan_text(out_dir)
    key_present = OTHER_KEY in text or FAKE_KEY in text
    field_name_present = '"field-' in text
    meta = json.loads((out_dir / "run_meta.json").read_text())
    safe_field_kept = '"ok": "kept"' in text
    print(
        f"field_name: exit_code={result.exit_code} "
        f"key_present={key_present} field_name_present={field_name_present} "
        f"safe_field_kept={safe_field_kept} "
        f"run_meta_redacted={meta['redacted']} out_dir={out_dir}"
    )
    assert result.exit_code == 0
    assert key_present is False
    assert field_name_present is False
    assert '"ok": "kept"' in text
    assert meta["redacted"] is True
    return out_dir


def main() -> int:
    print("OFFLINE SECURITY EVIDENCE - no real network; fictional credentials")
    redirect_check(307)
    redirect_check(308)
    redaction_check()
    error_redaction_check()
    bare_body_success_check()
    bare_body_error_check()
    field_name_check()
    print("security_evidence_exit=0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
