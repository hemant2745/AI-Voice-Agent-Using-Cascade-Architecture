"""Abstract provider contract for sequential LLM routing."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from llm.models import LLMRequest, LLMResponse


@runtime_checkable
class LLMProvider(Protocol):
    """Provider-independent asynchronous LLM interface."""

    @property
    def provider_name(self) -> str:
        """Canonical provider identifier (e.g. 'gemini')."""
        ...

    @property
    def model_name(self) -> str:
        """Configured model identifier for diagnostics."""
        ...

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a normalized text response for `request`."""
        ...

    async def close(self) -> None:
        """Release any underlying provider resources."""
        ...
