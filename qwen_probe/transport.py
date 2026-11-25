"""Transport layer for the Qwen/OpenAI-compatible interface."""

from __future__ import annotations

import ssl
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Union

import httpx
import openai
from openai import OpenAI


@dataclass
class TransportResponse:
    raw: Dict[str, Any]
    content: Optional[str]
    request_id: Optional[str]
    completion_id: Optional[str]
    usage: Optional[Dict[str, Any]]


class TransportError(Exception):
    """A transport failure with a small, testable classification."""

    def __init__(
        self,
        kind: str,
        message: str = "",
        status_code: Optional[int] = None,
        retry_after_s: Optional[float] = None,
        request_id: Optional[str] = None,
        cause_class: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.request_id = request_id
        self.cause_class = cause_class
        self.retryable = kind in {"rate_limit", "server", "timeout", "connection"}


class OpenAITransport:
    """Real transport. It is never used by the offline test suite."""

    simulation = False
    name = "openai"

    def __init__(
        self,
        api_base: str,
        api_key: str,
        timeout_s: float,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        # The SDK defaults to follow_redirects=True; that could forward the
        # image body to an unapproved host. Use an explicit no-redirect client.
        if http_client is None:
            http_client = httpx.Client(
                timeout=timeout_s,
                follow_redirects=False,
            )
        # Enforce the no-redirect policy even if a caller injects a client
        # configured with follow_redirects=True.
        http_client.follow_redirects = False
        self._http_client = http_client
        # SDK retries must be disabled: retries are managed only by the runner.
        self._client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=timeout_s,
            max_retries=0,
            http_client=http_client,
        )

    def create_image(
        self,
        model: str,
        prompt: str,
        image_data_url: Union[str, Sequence[str]],
        temperature: float,
        max_tokens: Optional[int] = None,
    ) -> TransportResponse:
        image_urls = [image_data_url] if isinstance(image_data_url, str) else image_data_url
        if not image_urls:
            raise ValueError("At least one image is required.")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    *[
                        {"type": "image_url", "image_url": {"url": url}}
                        for url in image_urls
                    ],
                ],
            }
        ]
        return self._create(model, messages, temperature, max_tokens)

    def create_text(
        self,
        model: str,
        prompt: str,
        temperature: float,
        max_tokens: Optional[int] = None,
    ) -> TransportResponse:
        messages = [{"role": "user", "content": prompt}]
        return self._create(model, messages, temperature, max_tokens)

    def _create(
        self,
        model: str,
        messages,
        temperature: float,
        max_tokens: Optional[int],
    ) -> TransportResponse:
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        try:
            response = self._client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - mapped and re-raised below
            raise self._map_exception(exc) from exc

        return self._extract_response(response)

    @staticmethod
    def _extract_response(response: Any) -> TransportResponse:
        try:
            raw = response.model_dump(mode="json")
        except Exception:
            try:
                raw = response.model_dump()
            except Exception:
                raw = {"repr": str(response)}
        if not isinstance(raw, dict):
            raw = {"value": raw}

        content = None
        choices = getattr(response, "choices", None) or []
        if choices:
            message = getattr(choices[0], "message", None)
            candidate = getattr(message, "content", None)
            if isinstance(candidate, str):
                content = candidate

        usage = None
        usage_obj = getattr(response, "usage", None)
        if usage_obj is not None:
            try:
                usage = usage_obj.model_dump()
            except Exception:
                usage = usage_obj if isinstance(usage_obj, dict) else None

        return TransportResponse(
            raw=raw,
            content=content,
            request_id=getattr(response, "_request_id", None),
            completion_id=getattr(response, "id", None),
            usage=usage,
        )

    @staticmethod
    def _ssl_cause(exc: Exception):
        """Walk the exception cause chain to find a TLS/certificate error."""

        current = exc
        seen = set()
        for _ in range(6):
            cause = getattr(current, "__cause__", None) or getattr(
                current, "__context__", None
            )
            if cause is None or id(cause) in seen:
                return None
            if isinstance(cause, (ssl.SSLError, ssl.CertificateError)):
                return cause
            seen.add(id(cause))
            current = cause
        return None

    @staticmethod
    def _map_exception(exc: Exception) -> TransportError:
        status_code = getattr(exc, "status_code", None)
        if status_code is None:
            response = getattr(exc, "response", None)
            status_code = getattr(response, "status_code", None)

        cause = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
        ssl_cause = OpenAITransport._ssl_cause(exc)
        cause_class = type(ssl_cause or cause).__name__ if (ssl_cause or cause) is not None else None

        request_id = getattr(exc, "request_id", None)
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None) if response is not None else None
        if request_id is None and headers is not None:
            try:
                request_id = headers.get("x-request-id") or headers.get("request-id")
            except Exception:
                request_id = None

        retry_after_s = None
        if headers is not None:
            try:
                raw_retry_after = headers.get("retry-after")
                if raw_retry_after is not None:
                    retry_after_s = float(raw_retry_after)
            except (TypeError, ValueError):
                retry_after_s = None

        if isinstance(status_code, int) and 300 <= status_code < 400:
            kind = "redirect"
        elif isinstance(exc, openai.AuthenticationError):
            kind = "auth"
            status_code = status_code or 401
        elif isinstance(exc, openai.PermissionDeniedError):
            kind = "permission"
            status_code = status_code or 403
        elif isinstance(exc, openai.NotFoundError):
            kind = "not_found"
            status_code = status_code or 404
        elif isinstance(exc, openai.BadRequestError):
            kind = "bad_request"
            status_code = status_code or 400
        elif isinstance(exc, openai.RateLimitError):
            kind = "rate_limit"
            status_code = status_code or 429
        elif isinstance(exc, openai.APITimeoutError):
            kind = "timeout"
        elif isinstance(exc, openai.APIConnectionError):
            if ssl_cause is not None:
                kind = "tls"
            else:
                kind = "connection"
        elif isinstance(exc, openai.InternalServerError):
            kind = "server"
            status_code = status_code or 500
        elif isinstance(exc, openai.APIStatusError):
            if status_code == 429:
                kind = "rate_limit"
            elif status_code is not None and status_code >= 500:
                kind = "server"
            elif status_code == 401:
                kind = "auth"
            elif status_code == 403:
                kind = "permission"
            elif status_code == 404:
                kind = "not_found"
            elif status_code == 400:
                kind = "bad_request"
            else:
                kind = "http"
        else:
            kind = "unknown"

        return TransportError(
            kind=kind,
            message=str(exc),
            status_code=status_code,
            retry_after_s=retry_after_s,
            request_id=request_id,
            cause_class=cause_class,
        )
