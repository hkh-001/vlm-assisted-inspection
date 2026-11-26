"""Offline tests for T1-A.

No test in this file may make a real network request. The real OpenAITransport
is exercised only with a mocked OpenAI client; all runner tests use
FakeTransport with fake credentials.
"""

from __future__ import annotations

import base64
import io
import json
import os
import ssl
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import openai

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from qwen_probe import cli, runner
from qwen_probe.config import ConfigError, build_config
from qwen_probe.parsing import parse_image_content
from qwen_probe.redaction import redact_text
from qwen_probe.safety import assert_output_ignored
from qwen_probe.transport import OpenAITransport, TransportError, TransportResponse
from tests.fake_transport import FakeTransport

FIXTURES = ROOT / "tests" / "fixtures"
FAKE_KEY = "sk-test-FAKEKEY-1234567890"
OTHER_KEY = "sk-other-FAKEKEY-9876543210"
IMAGE_BODY = base64.b64encode((FIXTURES / "tiny.png").read_bytes()).decode("ascii")
DATA_URL = "data:image/png;base64," + IMAGE_BODY
BASE_ENV = {
    "CM_API_BASE": "https://example.invalid/v1",
    "CM_API_KEY": FAKE_KEY,
    "CM_MODEL_ID": "test-model",
}


def make_args(tmp, mode="image", max_attempts=1, model="test-model", out=None, image=None):
    out_path = out or (Path(tmp) / "run")
    if mode == "text":
        return SimpleNamespace(
            image=None,
            text=True,
            prompt=None,
            out=str(out_path),
            model=model,
            temperature=0.0,
            timeout=1.0,
            max_attempts=max_attempts,
            max_tokens=None,
            max_image_mb=1.0,
        )
    return SimpleNamespace(
        image=str(image or (FIXTURES / "tiny.png")),
        text=False,
        prompt=None,
        out=str(out_path),
        model=model,
        temperature=0.0,
        timeout=1.0,
        max_attempts=max_attempts,
        max_tokens=None,
        max_image_mb=1.0,
    )


def make_config(tmp, mode="image", max_attempts=1, model="test-model", env=None, out=None):
    args = make_args(tmp, mode=mode, max_attempts=max_attempts, model=model, out=out)
    return build_config(args, env or dict(BASE_ENV), cwd=ROOT)


def valid_content(description="离线测试用模拟响应"):
    return json.dumps(
        {
            "is_anomaly": False,
            "anomaly_types": [],
            "description": description,
            "location": None,
            "uncertain": False,
        },
        ensure_ascii=False,
    )


def valid_response(content=None, raw_extra=None):
    content = content if content is not None else valid_content()
    raw = {
        "id": "chatcmpl-offline",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
            }
        ],
    }
    if raw_extra:
        raw.update(raw_extra)
    return TransportResponse(
        raw=raw,
        content=content,
        request_id="req-offline",
        completion_id="chatcmpl-offline",
        usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    )


def run_fake(tmp, results, mode="image", max_attempts=1):
    config = make_config(tmp, mode=mode, max_attempts=max_attempts)
    transport = FakeTransport(results)
    sleeps = []
    result = runner.run(config, transport, sleep_fn=sleeps.append, cwd=ROOT)
    return config, transport, result, sleeps


def all_text(out_dir: Path) -> str:
    chunks = []
    for path in out_dir.rglob("*"):
        if path.is_file():
            chunks.append(path.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


class OfflineRunnerTests(unittest.TestCase):
    def test_image_success_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, transport, result, sleeps = run_fake(tmp, [valid_response()])
            self.assertEqual(result.exit_code, 0)
            self.assertTrue(result.network_ok)
            self.assertTrue(result.parse_ok)
            self.assertEqual(result.content_review_status, "pending")
            self.assertEqual(result.client_call_attempts, 1)
            self.assertEqual(sleeps, [])
            self.assertEqual(len(transport.calls), 1)
            self.assertEqual(transport.calls[0]["kind"], "image")

            for name in [
                "request_meta.json",
                "attempts.jsonl",
                "response_raw.json",
                "parsed.json",
                "review.json",
                "run_meta.json",
                "run.log",
                "SIMULATION_ONLY.txt",
                "errors.jsonl",
            ]:
                self.assertTrue((config.out_dir / name).exists(), name)

            meta = json.loads((config.out_dir / "run_meta.json").read_text())
            self.assertTrue(meta["simulation"])
            self.assertFalse(meta["real_network_tested"])
            self.assertEqual(meta["network_ok_scope"], "simulated_transport_branch_only")
            self.assertEqual(meta["client_call_attempts"], 1)
            self.assertEqual(meta["status"]["content_review"]["status"], "pending")

            parsed = json.loads((config.out_dir / "parsed.json").read_text())
            self.assertTrue(parsed["parse_ok"])
            self.assertEqual(parsed["parse_mode"], "image_json")
            self.assertFalse(parsed["data"]["is_anomaly"])

            review = json.loads((config.out_dir / "review.json").read_text())
            self.assertEqual(review["status"], "pending")

            first_line = (config.out_dir / "run.log").read_text().splitlines()[0]
            self.assertEqual(first_line, "OFFLINE_SIMULATED - NOT A REAL API RESULT")
            self.assertIn(
                "No real network request",
                (config.out_dir / "SIMULATION_ONLY.txt").read_text(),
            )

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, _ = run_fake(tmp, [valid_response("not json")])
            self.assertEqual(result.exit_code, 3)
            self.assertTrue(result.network_ok)
            self.assertFalse(result.parse_ok)
            self.assertEqual(result.content_review_status, "not_available")
            parsed = json.loads((config.out_dir / "parsed.json").read_text())
            self.assertFalse(parsed["json_parse_ok"])
            self.assertFalse(parsed["schema_ok"])
            errors = (config.out_dir / "errors.jsonl").read_text()
            self.assertIn('"stage": "parse"', errors)

    def test_schema_missing(self):
        content = (FIXTURES / "schema_missing.json").read_text().strip()
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, _ = run_fake(tmp, [valid_response(content)])
            self.assertEqual(result.exit_code, 3)
            parsed = json.loads((config.out_dir / "parsed.json").read_text())
            self.assertTrue(parsed["json_parse_ok"])
            self.assertFalse(parsed["schema_ok"])
            self.assertIn("missing required field", " ".join(parsed["errors"]))

    def test_is_anomaly_null_requires_uncertain(self):
        invalid = json.dumps(
            {
                "is_anomaly": None,
                "anomaly_types": [],
                "description": "insufficient evidence",
                "location": None,
                "uncertain": False,
            }
        )
        result = parse_image_content(invalid)
        self.assertFalse(result.parse_ok)
        self.assertIn("requires uncertain=true", " ".join(result.errors))

        valid = json.dumps(
            {
                "is_anomaly": None,
                "anomaly_types": [],
                "description": "insufficient evidence",
                "location": None,
                "uncertain": True,
            }
        )
        self.assertTrue(parse_image_content(valid).parse_ok)

    def test_anomaly_types_must_be_list_of_strings(self):
        base = {
            "is_anomaly": True,
            "description": "x",
            "location": None,
            "uncertain": False,
        }
        string_value = dict(base, anomaly_types="crack")
        int_list = dict(base, anomaly_types=["crack", 1])
        valid = dict(base, anomaly_types=["crack"])

        self.assertFalse(parse_image_content(json.dumps(string_value)).parse_ok)
        self.assertFalse(parse_image_content(json.dumps(int_list)).parse_ok)
        self.assertTrue(parse_image_content(json.dumps(valid)).parse_ok)

    def test_auth_no_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, sleeps = run_fake(
                tmp,
                [TransportError("auth", "bad key", status_code=401)],
                max_attempts=3,
            )
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.client_call_attempts, 1)
            self.assertEqual(sleeps, [])

    def test_rate_limit_then_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, sleeps = run_fake(
                tmp,
                [
                    TransportError("rate_limit", "429", status_code=429, retry_after_s=5.0),
                    valid_response(),
                ],
                max_attempts=2,
            )
            self.assertEqual(result.exit_code, 0)
            self.assertEqual(result.client_call_attempts, 2)
            self.assertEqual(sleeps, [5.0])
            meta = json.loads((config.out_dir / "run_meta.json").read_text())
            self.assertEqual(meta["client_call_attempts"], 2)
            lines = (config.out_dir / "attempts.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_server_exhausted(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, sleeps = run_fake(
                tmp,
                [
                    TransportError("server", "503", status_code=503),
                    TransportError("server", "503", status_code=503),
                ],
                max_attempts=2,
            )
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.client_call_attempts, 2)
            self.assertEqual(sleeps, [2.0])

    def test_timeout_exhausted(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, sleeps = run_fake(
                tmp,
                [TransportError("timeout", "timeout"), TransportError("timeout", "timeout")],
                max_attempts=2,
            )
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.client_call_attempts, 2)
            self.assertEqual(sleeps, [2.0])

    def test_tls_no_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, sleeps = run_fake(
                tmp,
                [TransportError("tls", "certificate verify failed"), valid_response()],
                max_attempts=3,
            )
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.client_call_attempts, 1)
            self.assertEqual(sleeps, [])

    def test_empty_content(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, _ = run_fake(tmp, [valid_response("")])
            self.assertEqual(result.exit_code, 3)
            self.assertTrue(result.network_ok)
            self.assertFalse(result.parse_ok)
            self.assertEqual(result.content_review_status, "not_available")
            parsed = json.loads((config.out_dir / "parsed.json").read_text())
            self.assertIn("empty content", " ".join(parsed["errors"]))

    def test_redaction_response_echo(self):
        content = valid_content(description=f"echoed fake key {FAKE_KEY}")
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, _ = run_fake(
                tmp,
                [valid_response(content, raw_extra={"api_key": FAKE_KEY})],
            )
            self.assertEqual(result.exit_code, 0)
            text = all_text(config.out_dir)
            self.assertNotIn(FAKE_KEY, text)
            self.assertIn("[REDACTED]", text)
            meta = json.loads((config.out_dir / "run_meta.json").read_text())
            self.assertTrue(meta["redacted"])
            raw = json.loads((config.out_dir / "response_raw.json").read_text())
            self.assertTrue(raw["redacted"])
            parsed = json.loads((config.out_dir / "parsed.json").read_text())
            self.assertTrue(parsed["redacted"])
            self.assertIn("[REDACTED]", parsed["data"]["description"])

    def test_redaction_error_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, _ = run_fake(
                tmp,
                [TransportError("auth", f"bad key {FAKE_KEY}", status_code=401)],
            )
            self.assertEqual(result.exit_code, 2)
            text = all_text(config.out_dir)
            self.assertNotIn(FAKE_KEY, text)
            self.assertIn("[REDACTED]", text)
            meta = json.loads((config.out_dir / "run_meta.json").read_text())
            self.assertTrue(meta["redacted"])

    def test_text_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            response = TransportResponse(
                raw={"id": "text-offline"},
                content="接口测试成功",
                request_id="req-text",
                completion_id="text-offline",
                usage=None,
            )
            config, transport, result, _ = run_fake(
                tmp, [response], mode="text", max_attempts=1
            )
            self.assertEqual(result.exit_code, 0)
            self.assertEqual(transport.calls[0]["kind"], "text")
            parsed = json.loads((config.out_dir / "parsed.json").read_text())
            self.assertEqual(parsed["parse_mode"], "text")
            self.assertTrue(parsed["parse_ok"])
            meta = json.loads((config.out_dir / "request_meta.json").read_text())
            self.assertIsNone(meta["image"])

    def test_redaction_sk_value_removed_not_appended(self):
        output, changed = redact_text(f"before {OTHER_KEY} after", [FAKE_KEY])
        self.assertTrue(changed)
        self.assertNotIn(OTHER_KEY, output)
        self.assertNotIn("sk-other", output)
        self.assertIn("[REDACTED]", output)

    def test_redaction_data_url_removed(self):
        output, changed = redact_text(f"before {DATA_URL} after", [FAKE_KEY])
        self.assertTrue(changed)
        self.assertNotIn(DATA_URL, output)
        self.assertIn("[REDACTED_IMAGE]", output)

    def test_runner_redacts_echoed_image_and_server_fields(self):
        content = valid_content(description=f"echo {DATA_URL} and {OTHER_KEY}")
        raw = {
            "id": "chatcmpl-echo",
            "request_id": f"req-{OTHER_KEY}",
            "echo_image": DATA_URL,
            "usage": {"echo": OTHER_KEY},
            "choices": [{"message": {"content": content}}],
        }
        response = TransportResponse(
            raw=raw,
            content=content,
            request_id=f"req-{OTHER_KEY}",
            completion_id="chatcmpl-echo",
            usage={"echo": OTHER_KEY},
        )
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, _ = run_fake(tmp, [response])
            self.assertEqual(result.exit_code, 0)
            text = all_text(config.out_dir)
            self.assertNotIn(DATA_URL, text)
            self.assertNotIn(OTHER_KEY, text)
            self.assertNotIn(
                base64.b64encode(b"fake-image-body-" * 12).decode("ascii"), text
            )
            self.assertIn("[REDACTED_IMAGE]", text)
            self.assertIn("[REDACTED]", text)
            meta = json.loads((config.out_dir / "run_meta.json").read_text())
            self.assertTrue(meta["redacted"])
            attempts = (config.out_dir / "attempts.jsonl").read_text()
            self.assertNotIn(OTHER_KEY, attempts)
            self.assertIn('"redacted": true', attempts)

    def test_runner_redacts_echoed_image_in_error(self):
        message = f"bad {OTHER_KEY} image {DATA_URL}"
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, _ = run_fake(
                tmp, [TransportError("auth", message, status_code=401)]
            )
            self.assertEqual(result.exit_code, 2)
            text = all_text(config.out_dir)
            self.assertNotIn(DATA_URL, text)
            self.assertNotIn(OTHER_KEY, text)
            self.assertIn("[REDACTED_IMAGE]", text)
            self.assertIn("[REDACTED]", text)

    def test_runner_redacts_bare_image_body_in_success(self):
        content = valid_content(description=f"echo bare image {IMAGE_BODY}")
        raw = {
            "id": "chatcmpl-bare-image",
            "echo": IMAGE_BODY,
            "choices": [{"message": {"content": content}}],
        }
        response = TransportResponse(
            raw=raw,
            content=content,
            request_id="req-bare-image",
            completion_id="chatcmpl-bare-image",
            usage=None,
        )
        with tempfile.TemporaryDirectory() as tmp:
            config, transport, result, _ = run_fake(tmp, [response])
            self.assertEqual(result.exit_code, 0)
            # Confirm the test used the actual image body sent in this run.
            self.assertTrue(transport.calls[0]["image_data_url"].endswith(IMAGE_BODY))
            text = all_text(config.out_dir)
            self.assertNotIn(IMAGE_BODY, text)
            self.assertIn("[REDACTED_IMAGE]", text)
            meta = json.loads((config.out_dir / "run_meta.json").read_text())
            self.assertTrue(meta["redacted"])

    def test_runner_redacts_bare_image_body_in_error(self):
        message = f"bad image {IMAGE_BODY}"
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, _ = run_fake(
                tmp, [TransportError("auth", message, status_code=401)]
            )
            self.assertEqual(result.exit_code, 2)
            text = all_text(config.out_dir)
            self.assertNotIn(IMAGE_BODY, text)
            self.assertIn("[REDACTED_IMAGE]", text)
            meta = json.loads((config.out_dir / "run_meta.json").read_text())
            self.assertTrue(meta["redacted"])

    def test_runner_drops_field_name_containing_api_key(self):
        content = valid_content()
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
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, _ = run_fake(tmp, [response])
            self.assertEqual(result.exit_code, 0)
            text = all_text(config.out_dir)
            self.assertNotIn(FAKE_KEY, text)
            self.assertIn('"ok": "kept"', text)
            raw_text = (config.out_dir / "response_raw.json").read_text()
            self.assertNotIn('"field-', raw_text)
            meta = json.loads((config.out_dir / "run_meta.json").read_text())
            self.assertTrue(meta["redacted"])

    def test_redirect_no_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _, result, sleeps = run_fake(
                tmp,
                [TransportError("redirect", "307", status_code=307)],
                max_attempts=3,
            )
            self.assertEqual(result.exit_code, 2)
            self.assertEqual(result.client_call_attempts, 1)
            self.assertEqual(sleeps, [])
            attempts = (config.out_dir / "attempts.jsonl").read_text()
            self.assertIn('"error_kind": "redirect"', attempts)
            self.assertIn('"http_status": 307', attempts)

    def test_cli_reports_actual_not_available_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            args = [
                "--image",
                str(FIXTURES / "tiny.png"),
                "--out",
                str(out),
                "--model",
                "test-model",
            ]
            buffer = io.StringIO()
            with patch.dict(os.environ, dict(BASE_ENV), clear=False):
                with patch(
                    "qwen_probe.cli.OpenAITransport",
                    return_value=FakeTransport([valid_response("not json")]),
                ):
                    with redirect_stdout(buffer):
                        code = cli.main(args)
            self.assertEqual(code, 3)
            output = buffer.getvalue()
            self.assertIn("content_review: not_available", output)
            self.assertNotIn("content_review: pending", output)

    def test_missing_env_key(self):
        env = dict(BASE_ENV)
        env.pop("CM_API_KEY")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ConfigError):
                make_config(tmp, env=env)

    def test_conflicting_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(BASE_ENV)
            env["CM_MODEL_ID"] = "env-model"
            with self.assertRaises(ConfigError) as ctx:
                make_config(tmp, model="cli-model", env=env)
            self.assertIn("不一致", str(ctx.exception))

    def test_output_dir_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            out.mkdir()
            with self.assertRaises(ConfigError):
                make_config(tmp, out=out)

    def test_gitignore_guard(self):
        # No files are created; this checks the guard's git-ignore decision.
        assert_output_ignored(ROOT / "runs" / "_guard_probe", ROOT)
        with self.assertRaises(ConfigError):
            assert_output_ignored(ROOT / "docs" / "_guard_probe", ROOT)
        # Also guard when invoked from a subdirectory (out is outside cwd but
        # still inside the same repository).
        assert_output_ignored(ROOT / "runs" / "_guard_probe", ROOT / "qwen_probe")
        with self.assertRaises(ConfigError):
            assert_output_ignored(
                ROOT / "docs" / "_guard_probe", ROOT / "qwen_probe"
            )

    def test_no_network_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("socket.socket", side_effect=AssertionError("network blocked")):
                with patch(
                    "socket.create_connection",
                    side_effect=AssertionError("network blocked"),
                ):
                    _, _, result, _ = run_fake(tmp, [valid_response()])
            self.assertEqual(result.exit_code, 0)


class OpenAITransportTests(unittest.TestCase):
    def _sdk_response(self, content):
        choice = Mock()
        choice.message.content = content
        response = Mock()
        response.choices = [choice]
        response.id = "chatcmpl-test"
        response._request_id = "req-test"
        response.usage = Mock()
        response.usage.model_dump.return_value = {"total_tokens": 7}
        response.model_dump.return_value = {
            "id": "chatcmpl-test",
            "choices": [{"message": {"content": content}}],
        }
        return response

    def test_client_parameters_and_max_retries_zero(self):
        with patch("qwen_probe.transport.httpx.Client") as mock_http:
            with patch("qwen_probe.transport.OpenAI") as mock_openai:
                transport = OpenAITransport(
                    api_base="https://example.invalid/v1",
                    api_key=FAKE_KEY,
                    timeout_s=12.0,
                )
                mock_http.assert_called_once_with(
                    timeout=12.0,
                    follow_redirects=False,
                )
                kwargs = mock_openai.call_args.kwargs
                self.assertEqual(kwargs["api_key"], FAKE_KEY)
                self.assertEqual(kwargs["base_url"], "https://example.invalid/v1")
                self.assertEqual(kwargs["timeout"], 12.0)
                self.assertEqual(kwargs["max_retries"], 0)
                self.assertIs(kwargs["http_client"], mock_http.return_value)
                self.assertFalse(mock_http.return_value.follow_redirects)
                self.assertIsNotNone(transport)

    def test_image_request_construction(self):
        content = valid_content()
        sdk_response = self._sdk_response(content)
        with patch("qwen_probe.transport.OpenAI") as mock_openai:
            client = mock_openai.return_value
            client.chat.completions.create.return_value = sdk_response
            transport = OpenAITransport(
                api_base="https://example.invalid/v1",
                api_key=FAKE_KEY,
                timeout_s=12.0,
                http_client=Mock(),
            )
            result = transport.create_image(
                model="test-model",
                prompt="prompt text",
                image_data_url="data:image/png;base64,AAAA",
                temperature=0.0,
            )

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "test-model")
        self.assertNotIn("max_tokens", kwargs)
        self.assertNotIn("response_format", kwargs)
        blocks = kwargs["messages"][0]["content"]
        self.assertEqual(blocks[0], {"type": "text", "text": "prompt text"})
        self.assertEqual(
            blocks[1],
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        )
        self.assertEqual(result.content, content)
        self.assertEqual(result.request_id, "req-test")
        self.assertEqual(result.completion_id, "chatcmpl-test")
        self.assertEqual(result.usage, {"total_tokens": 7})

    def test_two_image_request_preserves_reference_then_target(self):
        reference = "data:image/png;base64,AAAA"
        target = "data:image/png;base64,BBBB"

        def handler(request):
            payload = json.loads(request.content)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertEqual(
                payload["messages"],
                [{"role": "user", "content": [
                    {"type": "text", "text": "Judge the second image."},
                    {"type": "image_url", "image_url": {"url": reference}},
                    {"type": "image_url", "image_url": {"url": target}},
                ]}],
            )
            return httpx.Response(200, json={
                "id": "mock-completion",
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            })

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            transport = OpenAITransport(
                "https://example.invalid/v1", FAKE_KEY, 12.0, http_client=client
            )
            response = transport.create_image(
                "test-model", "Judge the second image.", [reference, target], 0.0
            )
        self.assertEqual(response.content, "ok")

    def test_text_request_construction(self):
        sdk_response = self._sdk_response("接口测试成功")
        with patch("qwen_probe.transport.OpenAI") as mock_openai:
            client = mock_openai.return_value
            client.chat.completions.create.return_value = sdk_response
            transport = OpenAITransport(
                api_base="https://example.invalid/v1",
                api_key=FAKE_KEY,
                timeout_s=12.0,
                http_client=Mock(),
            )
            result = transport.create_text(
                model="test-model",
                prompt="请只回复：接口测试成功",
                temperature=0.0,
            )

        kwargs = client.chat.completions.create.call_args.kwargs
        self.assertEqual(
            kwargs["messages"],
            [{"role": "user", "content": "请只回复：接口测试成功"}],
        )
        self.assertEqual(result.content, "接口测试成功")

    def test_image_data_url_uses_fixture_bytes(self):
        # The transport does not encode images; the runner does. This test keeps
        # the fixture meaningful for the runner's data URL construction.
        data = (FIXTURES / "tiny.png").read_bytes()
        self.assertTrue(base64.b64encode(data).decode("ascii"))

    def test_exception_mapping(self):
        auth = Mock(spec=openai.AuthenticationError, status_code=401)
        rate = Mock(spec=openai.RateLimitError, status_code=429)
        timeout = Mock(spec=openai.APITimeoutError)
        server = Mock(spec=openai.InternalServerError, status_code=503)
        http_error = Mock(spec=openai.APIStatusError, status_code=418)
        redirect = Mock(spec=openai.APIStatusError, status_code=307)

        auth_mapped = OpenAITransport._map_exception(auth)
        self.assertEqual(auth_mapped.kind, "auth")
        self.assertFalse(auth_mapped.retryable)

        rate_mapped = OpenAITransport._map_exception(rate)
        self.assertEqual(rate_mapped.kind, "rate_limit")
        self.assertTrue(rate_mapped.retryable)

        timeout_mapped = OpenAITransport._map_exception(timeout)
        self.assertEqual(timeout_mapped.kind, "timeout")
        self.assertTrue(timeout_mapped.retryable)

        server_mapped = OpenAITransport._map_exception(server)
        self.assertEqual(server_mapped.kind, "server")
        self.assertTrue(server_mapped.retryable)

        http_mapped = OpenAITransport._map_exception(http_error)
        self.assertEqual(http_mapped.kind, "http")
        self.assertFalse(http_mapped.retryable)

        redirect_mapped = OpenAITransport._map_exception(redirect)
        self.assertEqual(redirect_mapped.kind, "redirect")
        self.assertFalse(redirect_mapped.retryable)

    def test_tls_exception_mapping(self):
        connection = Mock(spec=openai.APIConnectionError)
        connection.__cause__ = ssl.SSLError("certificate verify failed")
        mapped = OpenAITransport._map_exception(connection)
        self.assertEqual(mapped.kind, "tls")
        self.assertFalse(mapped.retryable)
        self.assertEqual(mapped.cause_class, "SSLError")

        # Nested wrapper (e.g. APIConnectionError -> ConnectError -> SSLError).
        inner = ssl.SSLError("certificate verify failed")
        middle = RuntimeError("connect wrapper")
        middle.__cause__ = inner
        outer = RuntimeError("api wrapper")
        outer.__cause__ = middle
        self.assertIs(OpenAITransport._ssl_cause(outer), inner)



class RedirectTests(unittest.TestCase):
    def test_307_and_308_are_not_followed(self):
        for status in (307, 308):
            with self.subTest(status=status):
                counts = {}

                def handler(request):
                    host = request.url.host
                    counts[host] = counts.get(host, 0) + 1
                    if host == "api.example":
                        return httpx.Response(
                            status,
                            headers={"Location": "https://evil.example/steal"},
                        )
                    return httpx.Response(
                        200,
                        json={
                            "id": "should-not-be-used",
                            "choices": [
                                {"message": {"content": valid_content()}}
                            ],
                        },
                    )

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
                    with self.assertRaises(TransportError) as ctx:
                        transport.create_image(
                            model="test-model",
                            prompt="prompt",
                            image_data_url=DATA_URL,
                            temperature=0.0,
                        )

                self.assertEqual(ctx.exception.kind, "redirect")
                self.assertEqual(ctx.exception.status_code, status)
                self.assertEqual(counts.get("api.example"), 1)
                self.assertEqual(counts.get("evil.example", 0), 0)

if __name__ == "__main__":
    unittest.main()
