"""Tests for the WebSocket handler's structured error events.

Verifies that AgenticGenerationStage._run_variant catches ProviderError
subclasses and sends variantError messages with the correct
error_category and is_retryable fields in the data payload.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.providers.errors import (
    ProviderAuthError,
    ProviderContentFilterError,
    ProviderContextLengthError,
    ProviderError,
    ProviderModelNotFoundError,
    ProviderRateLimitError,
    ProviderStreamError,
    ProviderTimeoutError,
)
from llm import Llm
from routes.generate_code import AgenticGenerationStage


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _MessageCapture:
    """Captures messages sent via send_message."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []

    async def send(
        self,
        msg_type: str,
        value: str | None,
        variant_index: int,
        data: dict[str, Any] | None,
        event_id: str | None,
    ) -> None:
        self.messages.append(
            {
                "type": msg_type,
                "value": value,
                "variant_index": variant_index,
                "data": data,
                "event_id": event_id,
            }
        )

    def variant_errors(self) -> list[dict[str, Any]]:
        return [m for m in self.messages if m["type"] == "variantError"]


def _make_stage(capture: _MessageCapture) -> AgenticGenerationStage:
    return AgenticGenerationStage(
        send_message=capture.send,
        openai_api_key="fake-key",
        openai_base_url=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        should_generate_images=False,
        file_state=None,
        option_codes=None,
    )


async def _run_variant_with_error(
    exc: BaseException,
    model: Llm = Llm.GPT_5_2_CODEX_HIGH,
) -> tuple[AgenticGenerationStage, _MessageCapture]:
    capture = _MessageCapture()
    stage = _make_stage(capture)

    with patch("routes.generate_code.Agent") as MockAgent:
        instance = MagicMock()
        instance.run = AsyncMock(side_effect=exc)
        MockAgent.return_value = instance
        await stage._run_variant(0, model, [{"role": "user", "content": "hi"}])

    return stage, capture


# ---------------------------------------------------------------------------
# Tests: structured error events
# ---------------------------------------------------------------------------

class TestVariantErrorStructure:
    """variantError events carry error_category and is_retryable in data."""

    @pytest.mark.asyncio
    async def test_provider_auth_error_sends_structured_event(self) -> None:
        exc = ProviderAuthError(
            "Incorrect API key.",
            provider="openai",
            http_status=401,
            is_retryable=False,
        )
        _, capture = await _run_variant_with_error(exc)
        errors = capture.variant_errors()
        assert len(errors) == 1
        err = errors[0]
        assert err["data"] is not None
        assert err["data"]["error_category"] == "ProviderAuthError"
        assert err["data"]["is_retryable"] is False
        assert err["value"] is not None
        assert "Incorrect API key" in err["value"]

    @pytest.mark.asyncio
    async def test_provider_rate_limit_sends_retryable(self) -> None:
        exc = ProviderRateLimitError(
            "Rate limit exceeded.",
            provider="openai",
            http_status=429,
            is_retryable=True,
        )
        _, capture = await _run_variant_with_error(exc)
        errors = capture.variant_errors()
        assert errors[0]["data"]["error_category"] == "ProviderRateLimitError"
        assert errors[0]["data"]["is_retryable"] is True

    @pytest.mark.asyncio
    async def test_provider_model_not_found_not_retryable(self) -> None:
        exc = ProviderModelNotFoundError(
            "Model not found.",
            provider="openai",
            http_status=404,
            is_retryable=False,
        )
        _, capture = await _run_variant_with_error(exc)
        errors = capture.variant_errors()
        assert errors[0]["data"]["error_category"] == "ProviderModelNotFoundError"
        assert errors[0]["data"]["is_retryable"] is False

    @pytest.mark.asyncio
    async def test_provider_timeout_sends_retryable(self) -> None:
        exc = ProviderTimeoutError(
            "Request timed out.",
            provider="gemini",
            is_retryable=True,
        )
        _, capture = await _run_variant_with_error(exc)
        errors = capture.variant_errors()
        assert errors[0]["data"]["error_category"] == "ProviderTimeoutError"
        assert errors[0]["data"]["is_retryable"] is True

    @pytest.mark.asyncio
    async def test_provider_stream_error_retryable(self) -> None:
        exc = ProviderStreamError(
            "Server error.",
            provider="anthropic",
            is_retryable=True,
        )
        _, capture = await _run_variant_with_error(exc)
        errors = capture.variant_errors()
        assert errors[0]["data"]["error_category"] == "ProviderStreamError"
        assert errors[0]["data"]["is_retryable"] is True

    @pytest.mark.asyncio
    async def test_provider_content_filter_not_retryable(self) -> None:
        exc = ProviderContentFilterError(
            "Content blocked.",
            provider="openai",
            is_retryable=False,
        )
        _, capture = await _run_variant_with_error(exc)
        errors = capture.variant_errors()
        assert errors[0]["data"]["error_category"] == "ProviderContentFilterError"
        assert errors[0]["data"]["is_retryable"] is False

    @pytest.mark.asyncio
    async def test_provider_context_length_not_retryable(self) -> None:
        exc = ProviderContextLengthError(
            "Input too long.",
            provider="openai",
            is_retryable=False,
        )
        _, capture = await _run_variant_with_error(exc)
        errors = capture.variant_errors()
        assert errors[0]["data"]["error_category"] == "ProviderContextLengthError"
        assert errors[0]["data"]["is_retryable"] is False

    @pytest.mark.asyncio
    async def test_generic_exception_sends_no_structured_data(self) -> None:
        """Non-provider exceptions use the legacy path with data=None."""
        exc = RuntimeError("unexpected crash")
        _, capture = await _run_variant_with_error(exc)
        errors = capture.variant_errors()
        assert len(errors) == 1
        assert errors[0]["data"] is None
        assert "unexpected crash" in (errors[0]["value"] or "")

    @pytest.mark.asyncio
    async def test_base_provider_error_sends_structured_data(self) -> None:
        """ProviderError (base class) is also caught and has structured data."""
        exc = ProviderError(
            "Unknown provider failure.",
            provider="anthropic",
            is_retryable=False,
        )
        _, capture = await _run_variant_with_error(exc)
        errors = capture.variant_errors()
        assert errors[0]["data"]["error_category"] == "ProviderError"
        assert errors[0]["data"]["is_retryable"] is False


# ---------------------------------------------------------------------------
# Tests: user message content
# ---------------------------------------------------------------------------

class TestVariantErrorMessages:
    """variantError value contains a user-friendly message, not internal details."""

    @pytest.mark.asyncio
    async def test_auth_error_message_not_empty(self) -> None:
        exc = ProviderAuthError("Incorrect API key.", provider="openai")
        _, capture = await _run_variant_with_error(exc)
        value = capture.variant_errors()[0]["value"]
        assert value
        assert len(value) > 5

    @pytest.mark.asyncio
    async def test_error_message_no_stack_trace(self) -> None:
        """Stack traces must never reach the frontend payload."""
        exc = ProviderStreamError("Server error.", provider="openai")
        _, capture = await _run_variant_with_error(exc)
        value = capture.variant_errors()[0]["value"] or ""
        assert "Traceback" not in value
        assert "File " not in value


# ---------------------------------------------------------------------------
# Tests: stream interruption cleanup
# ---------------------------------------------------------------------------

class TestStreamInterruption:
    """Partial-stream failures produce a single variantError and return empty string."""

    @pytest.mark.asyncio
    async def test_mid_stream_rate_limit_returns_empty(self) -> None:
        """_run_variant returns '' when a ProviderRateLimitError is raised."""
        exc = ProviderRateLimitError("Rate limit", provider="openai", is_retryable=True)
        capture = _MessageCapture()
        stage = _make_stage(capture)

        with patch("routes.generate_code.Agent") as MockAgent:
            instance = MagicMock()
            instance.run = AsyncMock(side_effect=exc)
            MockAgent.return_value = instance
            result = await stage._run_variant(
                0, Llm.GPT_5_2_CODEX_HIGH, [{"role": "user", "content": "hi"}]
            )

        assert result == ""
        assert len(capture.variant_errors()) == 1

    @pytest.mark.asyncio
    async def test_mid_stream_timeout_produces_one_error(self) -> None:
        exc = ProviderTimeoutError("Timeout", provider="gemini", is_retryable=True)
        capture = _MessageCapture()
        stage = _make_stage(capture)

        with patch("routes.generate_code.Agent") as MockAgent:
            instance = MagicMock()
            instance.run = AsyncMock(side_effect=exc)
            MockAgent.return_value = instance
            result = await stage._run_variant(
                1, Llm.GEMINI_3_FLASH_PREVIEW_HIGH, [{"role": "user", "content": "hi"}]
            )

        assert result == ""
        errors = capture.variant_errors()
        assert len(errors) == 1
        assert errors[0]["variant_index"] == 1
