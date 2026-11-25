"""Single-call runner with explicit retries, statuses, and redacted artifacts."""

from __future__ import annotations

import base64
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import openai

from .config import Config, ConfigError, api_base_public, utc_now_iso
from .parsing import parse_image_content, parse_text_content
from .redaction import redact_text, redact_value
from .safety import assert_output_ignored
from .transport import TransportError, TransportResponse


@dataclass
class RunResult:
    exit_code: int
    network_ok: bool
    parse_ok: bool
    out_dir: Path
    client_call_attempts: int
    simulation: bool
    content_review_status: str


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    if not records:
        path.write_text("", encoding="utf-8")
        return
    path.write_text(
        "\n".join(
            json.dumps(record, ensure_ascii=False, default=str) for record in records
        )
        + "\n",
        encoding="utf-8",
    )


def _backoff_delay(attempt_no: int, retry_after_s: Optional[float]) -> float:
    base = min(float(2 ** attempt_no), 10.0)
    if retry_after_s is not None:
        return min(max(base, retry_after_s), 30.0)
    return base


def _request_meta(config: Config, data_url: Optional[str], simulation: bool) -> Dict[str, Any]:
    image_meta = None
    if config.image is not None:
        image_meta = {
            "path": config.image.display_path,
            "sha256": config.image.sha256,
            "bytes": len(config.image.data),
            "mime": config.image.mime,
            "width": None,
            "height": None,
            "data_url_chars": len(data_url or ""),
        }

    prompt_meta = {
        "version": config.prompt_version,
        "path": config.prompt_display_path,
        "sha256": config.prompt_sha256,
        "characters": len(config.prompt_text),
    }

    return {
        "run_id": config.out_dir.name,
        "created_at": utc_now_iso(),
        "mode": config.mode,
        "model_id": config.model_id,
        "model_id_source": config.model_id_source,
        "model_id_conflict_rule": (
            "CLI/env conflict is rejected; /models vs written-ID conflict must "
            "be stopped and confirmed, never auto-overwritten"
        ),
        "api_base": api_base_public(config.api_base),
        "image": image_meta,
        "prompt": prompt_meta,
        "params": {
            "temperature": config.temperature,
            "timeout_s": config.timeout_s,
            "max_attempts": config.max_attempts,
            "max_tokens": config.max_tokens,
            "max_image_mb": config.max_image_mb,
        },
        "sdk": {
            "openai": openai.__version__,
            "python": platform.python_version(),
        },
        "simulation": simulation,
        "real_network_tested": not simulation,
        "notes": (
            [
                "OFFLINE SIMULATION: network_ok is a fake-transport branch result.",
                "No real network request was made; real Qwen connectivity was not tested.",
            ]
            if simulation
            else []
        ),
    }


def run(
    config: Config,
    transport: Any,
    sleep_fn: Callable[[float], None] = time.sleep,
    cwd: Optional[Path] = None,
) -> RunResult:
    cwd = (cwd or Path.cwd()).resolve()
    simulation = bool(getattr(transport, "simulation", False))
    transport_name = getattr(transport, "name", type(transport).__name__)

    # Requirement: verify .gitignore before creating any run output.
    assert_output_ignored(config.out_dir, cwd)

    try:
        config.out_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ConfigError(f"输出目录已存在，拒绝覆盖：{config.out_dir}") from exc

    started_at = utc_now_iso()
    image_body = None
    data_url = None
    if config.image is not None:
        image_body = base64.b64encode(config.image.data).decode("ascii")
        data_url = f"data:{config.image.mime};base64,{image_body}"
    secrets = [config.api_key]
    image_payloads = [image_body] if image_body else []
    request_meta_doc, request_meta_changed = redact_value(
        _request_meta(config, data_url, simulation), secrets, image_payloads
    )
    redacted_any = request_meta_changed
    _write_json(config.out_dir / "request_meta.json", request_meta_doc)

    attempts: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    last_response: Optional[TransportResponse] = None

    for attempt_no in range(1, config.max_attempts + 1):
        attempt_started = utc_now_iso()
        clock = time.perf_counter()
        try:
            if config.mode == "image":
                if data_url is None:
                    raise ConfigError("image mode requires image input")
                response = transport.create_image(
                    model=config.model_id,
                    prompt=config.prompt_text,
                    image_data_url=data_url,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                )
            else:
                response = transport.create_text(
                    model=config.model_id,
                    prompt=config.prompt_text,
                    temperature=config.temperature,
                    max_tokens=config.max_tokens,
                )
            latency_ms = round((time.perf_counter() - clock) * 1000.0, 3)
            last_response = response
            attempts.append(
                {
                    "attempt_no": attempt_no,
                    "started_at": attempt_started,
                    "latency_ms": latency_ms,
                    "outcome": "success",
                    "http_status": None,
                    "error_kind": None,
                    "retryable": False,
                    "will_retry": False,
                    "backoff_s": None,
                    "request_id": response.request_id,
                    "completion_id": response.completion_id,
                    "usage": response.usage,
                    "message": None,
                    "redacted": False,
                }
            )
            break

        except TransportError as exc:
            latency_ms = round((time.perf_counter() - clock) * 1000.0, 3)
            will_retry = bool(exc.retryable and attempt_no < config.max_attempts)
            backoff_s = _backoff_delay(attempt_no, exc.retry_after_s) if will_retry else None
            message, message_redacted = redact_text(exc.message, secrets, image_payloads)
            redacted_any = redacted_any or message_redacted
            attempts.append(
                {
                    "attempt_no": attempt_no,
                    "started_at": attempt_started,
                    "latency_ms": latency_ms,
                    "outcome": "error",
                    "http_status": exc.status_code,
                    "error_kind": exc.kind,
                    "retryable": exc.retryable,
                    "will_retry": will_retry,
                    "backoff_s": backoff_s,
                    "request_id": exc.request_id,
                    "completion_id": None,
                    "usage": None,
                    "message": message,
                    "redacted": message_redacted,
                }
            )
            errors.append(
                {
                    "stage": "transport",
                    "attempt_no": attempt_no,
                    "error_kind": exc.kind,
                    "http_status": exc.status_code,
                    "message": message,
                    "retryable": exc.retryable,
                    "retry_after_s": exc.retry_after_s,
                    "request_id": exc.request_id,
                    "cause_class": exc.cause_class,
                    "redacted": message_redacted,
                }
            )
            if not will_retry:
                break
            sleep_fn(float(backoff_s or 0.0))

        except Exception as exc:  # noqa: BLE001 - deliberate safety boundary
            latency_ms = round((time.perf_counter() - clock) * 1000.0, 3)
            message, message_redacted = redact_text(
                f"{type(exc).__name__}: {exc}", secrets, image_payloads
            )
            redacted_any = redacted_any or message_redacted
            attempts.append(
                {
                    "attempt_no": attempt_no,
                    "started_at": attempt_started,
                    "latency_ms": latency_ms,
                    "outcome": "error",
                    "http_status": None,
                    "error_kind": "unknown",
                    "retryable": False,
                    "will_retry": False,
                    "backoff_s": None,
                    "request_id": None,
                    "completion_id": None,
                    "usage": None,
                    "message": message,
                    "redacted": message_redacted,
                }
            )
            errors.append(
                {
                    "stage": "transport",
                    "attempt_no": attempt_no,
                    "error_kind": "unknown",
                    "http_status": None,
                    "message": message,
                    "retryable": False,
                    "retry_after_s": None,
                    "request_id": None,
                    "cause_class": type(exc).__name__,
                    "redacted": message_redacted,
                }
            )
            break

    network_ok = last_response is not None
    parse_result = None
    if last_response is not None:
        if config.mode == "image":
            parse_result = parse_image_content(last_response.content)
        else:
            parse_result = parse_text_content(last_response.content)

    parse_ok = bool(parse_result.parse_ok) if parse_result is not None else False

    response_doc: Dict[str, Any]
    if last_response is not None:
        raw_redacted, raw_changed = redact_value(last_response.raw, secrets, image_payloads)
        redacted_any = redacted_any or raw_changed
        response_doc = {
            "available": True,
            "simulation": simulation,
            "redacted": raw_changed,
            "response": raw_redacted,
        }
    else:
        response_doc = {
            "available": False,
            "simulation": simulation,
            "redacted": False,
            "reason": "no successful response",
        }

    parsed_doc: Dict[str, Any]
    if parse_result is not None:
        data_redacted, data_changed = redact_value(parse_result.data, secrets, image_payloads)
        redacted_any = redacted_any or data_changed
        redacted_errors = []
        errors_redacted = False
        for error in parse_result.errors:
            redacted_error, error_changed = redact_text(error, secrets, image_payloads)
            redacted_errors.append(redacted_error)
            errors_redacted = errors_redacted or error_changed
        redacted_any = redacted_any or errors_redacted
        parsed_doc = {
            "available": True,
            "simulation": simulation,
            "parse_mode": parse_result.parse_mode,
            "json_parse_ok": parse_result.json_parse_ok,
            "schema_ok": parse_result.schema_ok,
            "parse_ok": parse_result.parse_ok,
            "redacted": data_changed or errors_redacted,
            "data": data_redacted,
            "errors": redacted_errors,
        }
        if not parse_ok:
            errors.append(
                {
                    "stage": "parse",
                    "attempt_no": len(attempts),
                    "error_kind": "parse_error",
                    "http_status": None,
                    "message": "; ".join(redacted_errors) or "parse failed",
                    "retryable": False,
                    "retry_after_s": None,
                    "request_id": None,
                    "cause_class": None,
                    "redacted": errors_redacted,
                }
            )
    else:
        parsed_doc = {
            "available": False,
            "simulation": simulation,
            "parse_mode": None,
            "json_parse_ok": None,
            "schema_ok": None,
            "parse_ok": False,
            "redacted": False,
            "data": None,
            "errors": ["no successful response"],
        }

    content_review_status = "pending" if parse_ok else "not_available"
    review_doc = {
        "status": content_review_status,
        "simulation": simulation,
        "reviewer": None,
        "reviewed_at": None,
        "content_matches_image": None,
        "notes": "Human review only; the program does not fill this file.",
    }

    if not network_ok:
        exit_code = 2
    elif not parse_ok:
        exit_code = 3
    else:
        exit_code = 0

    finished_at = utc_now_iso()
    client_call_attempts = len(attempts)

    # Unified write-safety rule: every artifact below is redacted before it is
    # serialized, including data:image payloads and arbitrary echoed secrets.
    response_doc, changed = redact_value(response_doc, secrets, image_payloads)
    redacted_any = redacted_any or changed
    parsed_doc, changed = redact_value(parsed_doc, secrets, image_payloads)
    redacted_any = redacted_any or changed
    review_doc, changed = redact_value(review_doc, secrets, image_payloads)
    redacted_any = redacted_any or changed

    attempts_out: List[Dict[str, Any]] = []
    for attempt in attempts:
        redacted_attempt, changed = redact_value(attempt, secrets, image_payloads)
        if changed:
            redacted_attempt["redacted"] = True
        attempts_out.append(redacted_attempt)
        redacted_any = redacted_any or changed

    errors_out: List[Dict[str, Any]] = []
    for error in errors:
        redacted_error, changed = redact_value(error, secrets, image_payloads)
        if changed:
            redacted_error["redacted"] = True
        errors_out.append(redacted_error)
        redacted_any = redacted_any or changed

    log_lines = []
    if simulation:
        log_lines.append("OFFLINE_SIMULATED - NOT A REAL API RESULT")
    log_lines.extend(
        [
            f"run_id: {config.out_dir.name}",
            f"mode: {config.mode}",
            f"transport: {transport_name}",
            f"network_ok: {network_ok}",
            f"parse_ok: {parse_ok}",
            f"content_review: {content_review_status}",
            f"client_call_attempts: {client_call_attempts}",
            f"max_attempts: {config.max_attempts}",
            f"redacted: {redacted_any}",
            f"error_count: {len(errors_out)}",
            f"exit_code: {exit_code}",
        ]
    )
    if errors_out:
        last_error = errors_out[-1]
        log_lines.append(
            "last_error: {kind} at {stage} (attempt {attempt})".format(
                kind=last_error.get("error_kind"),
                stage=last_error.get("stage"),
                attempt=last_error.get("attempt_no"),
            )
        )
    log_text, log_changed = redact_text("\n".join(log_lines) + "\n", secrets, image_payloads)
    redacted_any = redacted_any or log_changed

    run_meta = {
        "run_id": config.out_dir.name,
        "mode": config.mode,
        "started_at": started_at,
        "finished_at": finished_at,
        "status": {
            "network_ok": network_ok,
            "parse_ok": parse_ok,
            "content_review": {
                "status": content_review_status,
                "file": "review.json",
            },
        },
        "client_call_attempts": client_call_attempts,
        "max_attempts": config.max_attempts,
        "exit_code": exit_code,
        "transport": transport_name,
        "simulation": simulation,
        "real_network_tested": not simulation,
        "network_ok_scope": (
            "simulated_transport_branch_only" if simulation else "real_transport"
        ),
        "redacted": redacted_any,
        "error_count": len(errors_out),
        "notes": (
            [
                "OFFLINE SIMULATED: network_ok validates only a program branch.",
                "No real network request was made; real Qwen connectivity was not tested.",
            ]
            if simulation
            else []
        ),
    }
    run_meta, meta_changed = redact_value(run_meta, secrets, image_payloads)
    if meta_changed:
        redacted_any = True
        run_meta["redacted"] = True

    _write_json(config.out_dir / "response_raw.json", response_doc)
    _write_json(config.out_dir / "parsed.json", parsed_doc)
    _write_json(config.out_dir / "review.json", review_doc)
    _write_jsonl(config.out_dir / "attempts.jsonl", attempts_out)
    _write_jsonl(config.out_dir / "errors.jsonl", errors_out)
    _write_json(config.out_dir / "run_meta.json", run_meta)
    (config.out_dir / "run.log").write_text(log_text, encoding="utf-8")

    if simulation:
        (config.out_dir / "SIMULATION_ONLY.txt").write_text(
            "OFFLINE SIMULATED\n"
            "This run used a fake transport. network_ok only validates a program branch.\n"
            "No real network request was made and no real Qwen connectivity was tested.\n",
            encoding="utf-8",
        )

    return RunResult(
        exit_code=exit_code,
        network_ok=network_ok,
        parse_ok=parse_ok,
        out_dir=config.out_dir,
        client_call_attempts=client_call_attempts,
        simulation=simulation,
        content_review_status=content_review_status,
    )
