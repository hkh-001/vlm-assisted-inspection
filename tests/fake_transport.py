"""Fake transport used only by offline tests and the offline demo."""

from __future__ import annotations

from typing import Any, Dict, List

from qwen_probe.transport import TransportError, TransportResponse


class FakeTransport:
    simulation = True
    name = "fake"

    def __init__(self, results: List[Any]) -> None:
        self._results = list(results)
        self.calls: List[Dict[str, Any]] = []

    def _next(self, kind: str, **kwargs: Any) -> TransportResponse:
        self.calls.append({"kind": kind, **kwargs})
        if not self._results:
            raise AssertionError("FakeTransport has no remaining results")
        item = self._results.pop(0)
        if isinstance(item, Exception):
            raise item
        if not isinstance(item, TransportResponse):
            raise TypeError(f"unexpected fake result: {type(item)!r}")
        return item

    def create_image(
        self,
        model: str,
        prompt: str,
        image_data_url: str,
        temperature: float,
        max_tokens=None,
    ) -> TransportResponse:
        return self._next(
            "image",
            model=model,
            prompt=prompt,
            image_data_url=image_data_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    def create_text(
        self,
        model: str,
        prompt: str,
        temperature: float,
        max_tokens=None,
    ) -> TransportResponse:
        return self._next(
            "text",
            model=model,
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
