"""Redaction helpers used before any response or error is written to disk."""

from __future__ import annotations

import re
from typing import Any, Iterable, Tuple

REDACTED = "[REDACTED]"
REDACTED_IMAGE = "[REDACTED_IMAGE]"

_SENSITIVE_KEY_EXACT = {
    "api_key",
    "apikey",
    "authorization",
    "x-api-key",
    "token",
    "access_token",
    "refresh_token",
    "secret",
    "password",
    "credential",
}

_SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "authorization",
    "password",
    "secret",
)

# These patterns keep a non-secret prefix such as "Bearer " or "api_key=".
_PREFIX_PATTERNS = (
    re.compile(r"(?i)(Bearer\s+)[^\s,;\"']+"),
    re.compile(r"(?i)(x-api-key\s*[:=]\s*)[^\s,;\"']+"),
    re.compile(r"(?i)(api[_-]?key\s*[:=]\s*)[^\s,;\"']+"),
)

# Replace embedded image payloads as a whole before any other rule.
_DATA_URL_PATTERN = re.compile(
    r"(?i)data:image/[a-z0-9.+-]+;base64,[a-z0-9+/=_-]+"
)

# Replace the entire sensitive value. In particular, the sk- pattern must NOT
# preserve its first group: the first group is the key itself.
_VALUE_PATTERNS = (
    re.compile(r"(?i)sk-[a-z0-9._\-]{8,}"),
)


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    if lowered in _SENSITIVE_KEY_EXACT:
        return True
    return any(part in lowered for part in _SENSITIVE_KEY_PARTS)


def redact_text(
    text: str,
    secrets: Iterable[str],
    image_payloads: Iterable[str] = (),
) -> Tuple[str, bool]:
    """Replace known secret values, credentials, and embedded image payloads."""

    if not isinstance(text, str):
        text = str(text)
    redacted = text
    changed = False

    # Replace embedded image payloads first so a key-like substring inside a
    # data URL cannot leave a partial payload behind.
    new_text, count = _DATA_URL_PATTERN.subn(REDACTED_IMAGE, redacted)
    if count:
        redacted = new_text
        changed = True

    # Bare base64 bodies are not guaranteed to keep their Data URL prefix:
    # gateways may echo only the base64 text. Replace the exact body actually
    # sent in this run, not just a generic pattern.
    for payload in image_payloads:
        if payload and payload in redacted:
            redacted = redacted.replace(payload, REDACTED_IMAGE)
            changed = True

    for secret in secrets:
        if secret and secret in redacted:
            redacted = redacted.replace(secret, REDACTED)
            changed = True

    for pattern in _VALUE_PATTERNS:
        new_text, count = pattern.subn(REDACTED, redacted)
        if count:
            redacted = new_text
            changed = True

    for pattern in _PREFIX_PATTERNS:
        new_text, count = pattern.subn(
            lambda match: match.group(1) + REDACTED,
            redacted,
        )
        if count:
            redacted = new_text
            changed = True

    return redacted, changed


def redact_value(
    value: Any,
    secrets: Iterable[str],
    image_payloads: Iterable[str] = (),
) -> Tuple[Any, bool]:
    """Recursively redact strings and sensitive keys in JSON-like values.

    Field names are checked too. A field name that contains a credential or an
    actual image body is dropped entirely rather than written back verbatim.
    """

    if isinstance(value, dict):
        result = {}
        changed = False
        for key, item in value.items():
            if isinstance(key, str):
                _, key_changed = redact_text(key, secrets, image_payloads)
                if key_changed:
                    # Do not retain a field name that itself contains a
                    # credential or image payload.
                    changed = True
                    continue
                if _is_sensitive_key(key):
                    result[key] = REDACTED
                    changed = True
                    continue
            redacted_item, item_changed = redact_value(
                item, secrets, image_payloads
            )
            result[key] = redacted_item
            changed = changed or item_changed
        return result, changed

    if isinstance(value, (list, tuple)):
        result_list = []
        changed = False
        for item in value:
            redacted_item, item_changed = redact_value(
                item, secrets, image_payloads
            )
            result_list.append(redacted_item)
            changed = changed or item_changed
        return result_list, changed

    if isinstance(value, str):
        return redact_text(value, secrets, image_payloads)

    return value, False
