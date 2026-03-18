"""Tests for engine error propagation.

Verifies that ProviderError subclasses raised by a provider session
propagate through the agent engine with context intact, that session.close()
is always called (cleanup), and that the max-turns safeguard raises the
correct custom exception.
"""
from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from agent.engine import AgentEngine
from agent.providers.base import ProviderTurn
from agent.providers.errors import (
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderStreamError,
    ProviderTimeoutError,
)
from llm import Llm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _noop_send(
    msg_type: str,
    value: str | None,
    variant_index: int,
    data: dict[str, Any] | None,
    event_id: str | None,
) -> None:
    return None


def _make_engine() -> AgentEngine:
    return AgentEngine(
        send_message=_noop_send,
        variant_index=0,
        openai_api_key=None,
        openai_base_url=None,
        anthropic_api_key=None,
        gemini_api_key=None,
        should_generate_images=False,
    )


class _FakeSession:
    """Minimal provider session that raises a given exception from stream_turn."""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc
        self.close_called = False
        self.close = AsyncMock(side_effect=self._mark_closed)

    async def _mark_closed(self) -> None:
        self.close_called = True

    async def stream_turn(self, on_event: Any) -> ProviderTurn:
        raise self._exc

    def append_tool_results(self, turn: ProviderTurn, executed: list[Any]) -> None:
        pass


class _InfiniteToolSession:
    """Provider session that always returns a tool call to trigger max-turns."""

    def __init__(self) -> None:
        self.close = AsyncMock()

    async def stream_turn(self, on_event: Any) -> ProviderTurn:
        from agent.tools import ToolCall
        return ProviderTurn(
            assistant_text="",
            tool_calls=[ToolCall(id="t1", name="create_file", arguments={"path": "x.html", "content": "<html/>"})],
        )

    def append_tool_results(self, turn: ProviderTurn, executed: list[Any]) -> None:
        pass


# ---------------------------------------------------------------------------
# Tests: error propagation
# ---------------------------------------------------------------------------

class TestEngineErrorPropagation:
    """ProviderError raised by stream_turn propagates out of engine.run()."""

    @pytest.mark.asyncio
    async def test_provider_auth_error_propagates(self) -> None:
        engine = _make_engine()
        exc = ProviderAuthError(
            "Bad key",
            provider="openai",
            model="gpt-5",
            http_status=401,
        )
        session = _FakeSession(exc)

        with patch("agent.engine.create_provider_session", return_value=session):
            with pytest.raises(ProviderAuthError) as exc_info:
                await engine.run(
                    Llm.GPT_5_2_CODEX_HIGH,
                    [{"role": "user", "content": "hi"}],
                )
        assert exc_info.value is exc

    @pytest.mark.asyncio
    async def test_provider_rate_limit_error_propagates(self) -> None:
        engine = _make_engine()
        exc = ProviderRateLimitError(
            "Rate limit",
            provider="anthropic",
            is_retryable=True,
        )
        session = _FakeSession(exc)

        with patch("agent.engine.create_provider_session", return_value=session):
            with pytest.raises(ProviderRateLimitError) as exc_info:
                await engine.run(
                    Llm.CLAUDE_SONNET_4_6,
                    [{"role": "user", "content": "hi"}],
                )
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_provider_timeout_error_propagates(self) -> None:
        engine = _make_engine()
        exc = ProviderTimeoutError("Timeout", provider="gemini", is_retryable=True)
        session = _FakeSession(exc)

        with patch("agent.engine.create_provider_session", return_value=session):
            with pytest.raises(ProviderTimeoutError):
                await engine.run(
                    Llm.GEMINI_3_FLASH_PREVIEW_HIGH,
                    [{"role": "user", "content": "hi"}],
                )

    @pytest.mark.asyncio
    async def test_error_context_intact_after_propagation(self) -> None:
        engine = _make_engine()
        exc = ProviderAuthError(
            "Incorrect API key",
            provider="openai",
            model="gpt-5",
            http_status=401,
            is_retryable=False,
        )
        session = _FakeSession(exc)

        with patch("agent.engine.create_provider_session", return_value=session):
            with pytest.raises(ProviderAuthError) as exc_info:
                await engine.run(
                    Llm.GPT_5_2_CODEX_HIGH,
                    [{"role": "user", "content": "hi"}],
                )
        err = exc_info.value
        assert err.provider == "openai"
        assert err.model == "gpt-5"
        assert err.http_status == 401
        assert not err.is_retryable
        assert err.error_category == "ProviderAuthError"


# ---------------------------------------------------------------------------
# Tests: session cleanup (close() always called)
# ---------------------------------------------------------------------------

class TestEngineSessionCleanup:
    """session.close() is always called, even when an error occurs."""

    @pytest.mark.asyncio
    async def test_close_called_on_provider_error(self) -> None:
        engine = _make_engine()
        exc = ProviderStreamError("Server error", is_retryable=True)
        session = _FakeSession(exc)

        with patch("agent.engine.create_provider_session", return_value=session):
            with pytest.raises(ProviderStreamError):
                await engine.run(
                    Llm.GPT_5_2_CODEX_HIGH,
                    [{"role": "user", "content": "hi"}],
                )
        session.close.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_close_called_on_generic_error(self) -> None:
        engine = _make_engine()
        session = _FakeSession(ValueError("unexpected"))

        with patch("agent.engine.create_provider_session", return_value=session):
            with pytest.raises(ValueError):
                await engine.run(
                    Llm.GPT_5_2_CODEX_HIGH,
                    [{"role": "user", "content": "hi"}],
                )
        session.close.assert_awaited_once()


# ---------------------------------------------------------------------------
# Tests: max-turns safeguard
# ---------------------------------------------------------------------------

class TestEngineMaxTurns:
    """Exceeding max tool turns raises ProviderStreamError."""

    @pytest.mark.asyncio
    async def test_max_turns_raises_provider_stream_error(self) -> None:
        engine = _make_engine()
        session = _InfiniteToolSession()

        # Patch tool execution to always return a no-op result
        with patch("agent.engine.create_provider_session", return_value=session):
            with patch.object(engine.tool_runtime, "execute", new_callable=AsyncMock) as mock_exec:
                from agent.tools import ToolExecutionResult
                mock_exec.return_value = ToolExecutionResult(
                    ok=True,
                    result={"content": "done"},
                    summary={"content": "done"},
                    updated_content=None,
                )
                with pytest.raises(ProviderStreamError) as exc_info:
                    await engine.run(
                        Llm.GPT_5_2_CODEX_HIGH,
                        [{"role": "user", "content": "hi"}],
                    )
        assert "maximum tool turns" in str(exc_info.value).lower()
