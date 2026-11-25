"""Strict parsing and interface-test schema validation.

The schema here is deliberately small and is NOT a formal anomaly-evaluation
protocol. In particular, is_anomaly may be null when the image does not provide
enough evidence; in that case uncertain must be true.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ParseResult:
    parse_mode: str
    json_parse_ok: Optional[bool]
    schema_ok: Optional[bool]
    parse_ok: bool
    data: Optional[Dict[str, Any]]
    errors: List[str] = field(default_factory=list)


def parse_text_content(content: Optional[str]) -> ParseResult:
    if not isinstance(content, str) or not content.strip():
        return ParseResult(
            parse_mode="text",
            json_parse_ok=None,
            schema_ok=None,
            parse_ok=False,
            data=None,
            errors=["empty content"],
        )
    return ParseResult(
        parse_mode="text",
        json_parse_ok=None,
        schema_ok=None,
        parse_ok=True,
        data={"text": content},
        errors=[],
    )


def parse_image_content(content: Optional[str]) -> ParseResult:
    if not isinstance(content, str) or not content.strip():
        return ParseResult(
            parse_mode="image_json",
            json_parse_ok=False,
            schema_ok=False,
            parse_ok=False,
            data=None,
            errors=["empty content"],
        )

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        return ParseResult(
            parse_mode="image_json",
            json_parse_ok=False,
            schema_ok=False,
            parse_ok=False,
            data=None,
            errors=[f"invalid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"],
        )

    if not isinstance(parsed, dict):
        return ParseResult(
            parse_mode="image_json",
            json_parse_ok=True,
            schema_ok=False,
            parse_ok=False,
            data=None,
            errors=["top-level JSON value must be an object"],
        )

    errors: List[str] = []

    if "is_anomaly" not in parsed:
        errors.append("missing required field: is_anomaly")
    else:
        is_anomaly = parsed["is_anomaly"]
        if not (is_anomaly is True or is_anomaly is False or is_anomaly is None):
            errors.append("is_anomaly must be true, false, or null")

    if "uncertain" not in parsed:
        errors.append("missing required field: uncertain")
    elif not isinstance(parsed["uncertain"], bool):
        errors.append("uncertain must be a boolean")

    if (
        parsed.get("is_anomaly") is None
        and parsed.get("uncertain") is not True
    ):
        errors.append("is_anomaly=null requires uncertain=true")

    if "anomaly_types" not in parsed:
        errors.append("missing required field: anomaly_types")
    else:
        anomaly_types = parsed["anomaly_types"]
        if not isinstance(anomaly_types, list):
            errors.append("anomaly_types must be a list")
        elif not all(isinstance(item, str) for item in anomaly_types):
            errors.append("anomaly_types must contain only strings")

    if "description" not in parsed:
        errors.append("missing required field: description")
    elif not isinstance(parsed["description"], str):
        errors.append("description must be a string")

    if "location" in parsed:
        location = parsed["location"]
        if not (isinstance(location, str) or location is None):
            errors.append("location must be a string or null")

    schema_ok = not errors
    return ParseResult(
        parse_mode="image_json",
        json_parse_ok=True,
        schema_ok=schema_ok,
        parse_ok=schema_ok,
        data=parsed,
        errors=errors,
    )
