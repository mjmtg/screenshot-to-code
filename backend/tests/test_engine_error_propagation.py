# pyright: reportUnknownVariableType=false
"""Tests for engine error propagation and WebSocket variant error events."""
import asyncio
from typing import Any, Dict, List, Optional
from unittest.mock import AsyncMock, MagicMock, patch
import pytest

from agent.providers.errors import (
    ProviderAuthError,
    ProviderRateLimitError,
    ProviderStreamError,
    ProviderTimeoutError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _messages() -> List[Any]:
    return [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]


async def _noop(*_: Any, **__: Any) -> None:
    pass


# ---------------------------------------------------------------------------
# Engine error propagation tests
# ---------------------------------------------------------------------------

class TestEngineErrorPropagation:
    """Verify that errors raised inside _run_with_session propagate out of AgentEngine.run."""

    def _make_engine(self) -> Any:
        from agent.engine import AgentEngine

        async def send_msg(
            msg_type: str,
            value: Optional[str],
            variant_index: int,
            data: Optional[Dict[str, Any]],
            event_id: Optional[str],
        ) -> None:
            pass

        engine = AgentEngine(
            send_message=send_msg,
            variant_index=0,
            openai_api_key=None,
            openai_base_url=None,
            anthropic_api_key=None,
            gemini_api_key=None,
            should_generate_images=False,
        )
        return engine

    async def test_provider_error_propagates(self) -> None:
        """ProviderError raised by session.stream_turn propagates out of engine.run."""
        from agent.engine import AgentEngine
        from llm import Llm

        engine = self._make_engine()
        assert isinstance(engine, AgentEngine)

        exc = ProviderRateLimitError("rate limited", provider="openai", model="gpt-4")

        fake_session = MagicMock()
        fake_session.stream_turn = AsyncMock(side_effect=exc)
        fake_session.close = AsyncMock()

        with patch("agent.engine.create_provider_session", return_value=fake_session):
            with pytest.raises(ProviderRateLimitError) as info:
                await engine.run(Llm.GPT_4_1_2025_04_14, _messages())

        # session.close() must still be called (finally block)
        fake_session.close.assert_awaited_once()
        assert info.value is exc

    async def test_auth_error_propagates(self) -> None:
        from agent.engine import AgentEngine
        from llm import Llm

        engine = self._make_engine()
        assert isinstance(engine, AgentEngine)

        exc = ProviderAuthError("bad key", provider="anthropic", model="claude-3")

        fake_session = MagicMock()
        fake_session.stream_turn = AsyncMock(side_effect=exc)
        fake_session.close = AsyncMock()

        with patch("agent.engine.create_provider_session", return_value=fake_session):
            with pytest.raises(ProviderAuthError):
                await engine.run(Llm.CLAUDE_SONNET_4_6, _messages())

        fake_session.close.assert_awaited_once()

    async def test_stream_error_propagates(self) -> None:
        from agent.engine import AgentEngine
        from llm import Llm

        engine = self._make_engine()
        exc = ProviderStreamError("stream broke", provider="gemini", model="gemini-pro")

        fake_session = MagicMock()
        fake_session.stream_turn = AsyncMock(side_effect=exc)
        fake_session.close = AsyncMock()

        with patch("agent.engine.create_provider_session", return_value=fake_session):
            with pytest.raises(ProviderStreamError):
                await engine.run(Llm.GEMINI_3_FLASH_PREVIEW_HIGH, _messages())

        fake_session.close.assert_awaited_once()


# ---------------------------------------------------------------------------
# WebSocket variant error event tests
# ---------------------------------------------------------------------------

class TestWebSocketVariantErrorEvents:
    """Verify AgenticGenerationStage sends structured variantError events."""

    def _make_stage(self) -> tuple[Any, List[Any]]:
        from routes.generate_code import AgenticGenerationStage

        sent: List[Any] = []

        async def send_msg(
            msg_type: str,
            value: Optional[str],
            variant_index: int,
            data: Optional[Dict[str, Any]],
            event_id: Optional[str],
        ) -> None:
            sent.append({"type": msg_type, "value": value, "index": variant_index, "data": data})

        stage = AgenticGenerationStage(
            send_message=send_msg,  # type: ignore[arg-type]
            openai_api_key=None,
            openai_base_url=None,
            anthropic_api_key=None,
            gemini_api_key=None,
            should_generate_images=False,
            file_state=None,
            option_codes=[],
        )
        return stage, sent

    async def _run_with_exc(self, exc: Exception) -> List[Any]:
        from routes.generate_code import AgenticGenerationStage
        from llm import Llm

        stage, sent = self._make_stage()
        assert isinstance(stage, AgenticGenerationStage)

        fake_agent = MagicMock()
        fake_agent.run = AsyncMock(side_effect=exc)

        with patch("routes.generate_code.Agent", return_value=fake_agent):
            await stage.process_variants([Llm.GPT_4_1_2025_04_14], _messages())

        return sent

    async def test_provider_rate_limit_sends_structured_event(self) -> None:
        exc = ProviderRateLimitError("rate limited", provider="openai", model="gpt-4")
        sent = await self._run_with_exc(exc)

        error_events = [m for m in sent if m["type"] == "variantError"]
        assert len(error_events) == 1
        ev = error_events[0]
        assert ev["data"] is not None
        assert ev["data"]["error_category"] == "rate_limit"
        assert ev["data"]["is_retryable"] is True

    async def test_provider_auth_sends_structured_event(self) -> None:
        exc = ProviderAuthError("bad key", provider="anthropic", model="claude-3")
        sent = await self._run_with_exc(exc)

        error_events = [m for m in sent if m["type"] == "variantError"]
        assert len(error_events) == 1
        ev = error_events[0]
        assert ev["data"]["error_category"] == "auth_error"
        assert ev["data"]["is_retryable"] is False

    async def test_provider_timeout_sends_structured_event(self) -> None:
        exc = ProviderTimeoutError("timed out", provider="gemini", model="gemini-pro")
        sent = await self._run_with_exc(exc)

        error_events = [m for m in sent if m["type"] == "variantError"]
        assert len(error_events) == 1
        assert error_events[0]["data"]["is_retryable"] is True

    async def test_generic_exception_still_sends_variant_error(self) -> None:
        exc = RuntimeError("something else")
        sent = await self._run_with_exc(exc)

        error_events = [m for m in sent if m["type"] == "variantError"]
        assert len(error_events) == 1
        # Generic exception has no structured data
        assert error_events[0]["data"] is None

    async def test_error_value_does_not_contain_sensitive_info(self) -> None:
        """The error message sent to clients must not include API keys."""
        exc = ProviderAuthError(
            "Invalid Anthropic API key.",
            provider="anthropic",
            model="claude-3",
            http_status=401,
        )
        sent = await self._run_with_exc(exc)
        error_events = [m for m in sent if m["type"] == "variantError"]
        value = error_events[0]["value"] or ""
        assert "sk-" not in value
        assert "api_key" not in value.lower()


# ---------------------------------------------------------------------------
# Stream interruption tests
# ---------------------------------------------------------------------------

class TestStreamInterruption:
    """Verify that partial agent state is cleaned up when stream fails mid-turn."""

    async def test_session_close_called_on_stream_error(self) -> None:
        """engine.run must call session.close() even when stream_turn raises mid-stream."""
        from agent.engine import AgentEngine
        from llm import Llm

        async def send_msg(*_: Any, **__: Any) -> None:
            pass

        engine = AgentEngine(
            send_message=send_msg,
            variant_index=0,
            openai_api_key=None,
            openai_base_url=None,
            anthropic_api_key=None,
            gemini_api_key=None,
            should_generate_images=False,
        )

        exc = ProviderStreamError("mid-stream failure")
        fake_session = MagicMock()
        fake_session.stream_turn = AsyncMock(side_effect=exc)
        fake_session.close = AsyncMock()

        with patch("agent.engine.create_provider_session", return_value=fake_session):
            with pytest.raises(ProviderStreamError):
                await engine.run(Llm.GPT_4_1_2025_04_14, _messages())

        # close must be called exactly once despite the error
        fake_session.close.assert_awaited_once()

    async def test_multiple_variants_one_fails_others_succeed(self) -> None:
        """When one variant stream fails, other variants should still complete."""
        from routes.generate_code import AgenticGenerationStage
        from llm import Llm

        sent: List[Any] = []

        async def send_msg(
            msg_type: str,
            value: Optional[str],
            variant_index: int,
            data: Optional[Dict[str, Any]],
            event_id: Optional[str],
        ) -> None:
            sent.append({"type": msg_type, "value": value, "index": variant_index, "data": data})

        stage = AgenticGenerationStage(
            send_message=send_msg,  # type: ignore[arg-type]
            openai_api_key=None,
            openai_base_url=None,
            anthropic_api_key=None,
            gemini_api_key=None,
            should_generate_images=False,
            file_state=None,
            option_codes=[],
        )

        call_count = 0

        async def run_side_effect(model: Any, messages: Any) -> str:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ProviderRateLimitError("rate limited")
            return "<html>ok</html>"

        fake_agent = MagicMock()
        fake_agent.run = AsyncMock(side_effect=run_side_effect)

        with patch("routes.generate_code.Agent", return_value=fake_agent):
            completions = await stage.process_variants(
                [Llm.GPT_4_1_2025_04_14, Llm.GPT_4_1_2025_04_14], _messages()
            )

        # Variant 0 failed, variant 1 succeeded
        assert 1 in completions
        assert completions[1] == "<html>ok</html>"
        assert 0 not in completions

        error_events = [m for m in sent if m["type"] == "variantError"]
        assert len(error_events) == 1
        assert error_events[0]["index"] == 0
