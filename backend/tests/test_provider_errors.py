"""Tests for provider error mapping: each SDK-specific exception is mapped to
the correct ProviderError subclass with all context fields populated."""
from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from agent.providers.anthropic.provider import AnthropicProviderSession
from agent.providers.errors import (
    ProviderAuthError,
    ProviderContentFilterError,
    ProviderContextLengthError,
    ProviderModelNotFoundError,
    ProviderRateLimitError,
    ProviderStreamError,
    ProviderTimeoutError,
)
from agent.providers.gemini import GeminiProviderSession
from agent.providers.openai import OpenAIProviderSession
from llm import Llm


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fake_openai_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.com/v1/responses")


def _fake_openai_response(status: int) -> httpx.Response:
    return httpx.Response(status, request=_fake_openai_request())


def _fake_anthropic_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def _fake_anthropic_response(status: int) -> httpx.Response:
    return httpx.Response(status, request=_fake_anthropic_request())


async def _noop_sink(_: Any) -> None:
    return None


def _openai_session() -> OpenAIProviderSession:
    client = MagicMock()
    client.close = AsyncMock()
    return OpenAIProviderSession(
        client=client,  # type: ignore[arg-type]
        model=Llm.GPT_5_2_CODEX_HIGH,
        prompt_messages=[{"role": "user", "content": "hello"}],
        tools=[],
    )


def _anthropic_session() -> AnthropicProviderSession:
    client = MagicMock()
    client.close = AsyncMock()
    return AnthropicProviderSession(
        client=client,  # type: ignore[arg-type]
        model=Llm.CLAUDE_SONNET_4_6,
        prompt_messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hello"},
        ],
        tools=[],
    )


def _gemini_session() -> GeminiProviderSession:
    client = MagicMock()
    return GeminiProviderSession(
        client=client,  # type: ignore[arg-type]
        model=Llm.GEMINI_3_FLASH_PREVIEW_HIGH,
        prompt_messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "hello"},
        ],
        tools=[],
    )


# ---------------------------------------------------------------------------
# OpenAI Provider
# ---------------------------------------------------------------------------

class TestOpenAIProviderErrors:
    """OpenAI SDK exceptions → ProviderError subclasses."""

    def _raise_in_create(self, session: OpenAIProviderSession, exc: BaseException) -> None:
        session._client.responses.create = AsyncMock(side_effect=exc)  # type: ignore[attr-defined]

    @pytest.mark.asyncio
    async def test_authentication_error(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        e = openai.AuthenticationError(
            message="Invalid API key",
            response=_fake_openai_response(401),
            body={"error": {"message": "Invalid API key"}},
        )
        self._raise_in_create(session, e)
        with pytest.raises(ProviderAuthError) as exc_info:
            await session.stream_turn(_noop_sink)
        err = exc_info.value
        assert err.provider == "openai"
        assert err.http_status == 401
        assert err.original_exception is e
        assert not err.is_retryable
        assert err.error_category == "ProviderAuthError"

    @pytest.mark.asyncio
    async def test_permission_denied_error(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        e = openai.PermissionDeniedError(
            message="Permission denied",
            response=_fake_openai_response(403),
            body=None,
        )
        self._raise_in_create(session, e)
        with pytest.raises(ProviderAuthError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.http_status == 403

    @pytest.mark.asyncio
    async def test_not_found_error(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        e = openai.NotFoundError(
            message="Model not found",
            response=_fake_openai_response(404),
            body=None,
        )
        self._raise_in_create(session, e)
        with pytest.raises(ProviderModelNotFoundError) as exc_info:
            await session.stream_turn(_noop_sink)
        err = exc_info.value
        assert err.provider == "openai"
        assert err.http_status == 404
        assert not err.is_retryable

    @pytest.mark.asyncio
    async def test_rate_limit_error(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        e = openai.RateLimitError(
            message="Rate limit exceeded",
            response=_fake_openai_response(429),
            body=None,
        )
        self._raise_in_create(session, e)
        with pytest.raises(ProviderRateLimitError) as exc_info:
            await session.stream_turn(_noop_sink)
        err = exc_info.value
        assert err.http_status == 429
        assert err.is_retryable
        assert err.error_category == "ProviderRateLimitError"

    @pytest.mark.asyncio
    async def test_bad_request_context_length(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        e = openai.BadRequestError(
            message="context_length_exceeded",
            response=_fake_openai_response(400),
            body={"error": {"code": "context_length_exceeded"}},
        )
        self._raise_in_create(session, e)
        with pytest.raises(ProviderContextLengthError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.provider == "openai"

    @pytest.mark.asyncio
    async def test_bad_request_content_filter(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        e = openai.BadRequestError(
            message="content_filter violation detected",
            response=_fake_openai_response(400),
            body={"error": {"code": "content_policy_violation"}},
        )
        self._raise_in_create(session, e)
        with pytest.raises(ProviderContentFilterError):
            await session.stream_turn(_noop_sink)

    @pytest.mark.asyncio
    async def test_timeout_error(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        e = openai.APITimeoutError(request=_fake_openai_request())
        self._raise_in_create(session, e)
        with pytest.raises(ProviderTimeoutError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_internal_server_error(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        e = openai.InternalServerError(
            message="Internal error",
            response=_fake_openai_response(500),
            body=None,
        )
        self._raise_in_create(session, e)
        with pytest.raises(ProviderStreamError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_connection_error(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        e = openai.APIConnectionError(request=_fake_openai_request())
        self._raise_in_create(session, e)
        with pytest.raises(ProviderStreamError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable
        assert exc_info.value.provider == "openai"

    @pytest.mark.asyncio
    async def test_exception_chain_preserved(self) -> None:
        import openai  # type: ignore[import]
        session = _openai_session()
        original = openai.RateLimitError(
            message="quota",
            response=_fake_openai_response(429),
            body=None,
        )
        self._raise_in_create(session, original)
        with pytest.raises(ProviderRateLimitError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.__cause__ is original
        assert exc_info.value.original_exception is original


# ---------------------------------------------------------------------------
# Anthropic Provider
# ---------------------------------------------------------------------------

class _FakeAnthropicStream:
    """Async context manager that either raises at entry or after iteration."""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    async def __aenter__(self) -> "_FakeAnthropicStream":
        raise self._exc

    async def __aexit__(self, *args: Any) -> None:
        pass

    def __aiter__(self) -> "_FakeAnthropicStream":
        return self

    async def __anext__(self) -> Any:
        raise StopAsyncIteration


class TestAnthropicProviderErrors:
    """Anthropic SDK exceptions → ProviderError subclasses."""

    def _configure_session(self, session: AnthropicProviderSession, exc: BaseException) -> None:
        session._client.messages.stream = MagicMock(  # type: ignore[attr-defined]
            return_value=_FakeAnthropicStream(exc)
        )

    @pytest.mark.asyncio
    async def test_authentication_error(self) -> None:
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        e = anthropic.AuthenticationError(
            message="Invalid API key",
            response=_fake_anthropic_response(401),
            body=None,
        )
        self._configure_session(session, e)
        with pytest.raises(ProviderAuthError) as exc_info:
            await session.stream_turn(_noop_sink)
        err = exc_info.value
        assert err.provider == "anthropic"
        assert err.http_status == 401
        assert err.original_exception is e
        assert not err.is_retryable

    @pytest.mark.asyncio
    async def test_rate_limit_error(self) -> None:
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        e = anthropic.RateLimitError(
            message="Rate limit exceeded",
            response=_fake_anthropic_response(429),
            body=None,
        )
        self._configure_session(session, e)
        with pytest.raises(ProviderRateLimitError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable
        assert exc_info.value.http_status == 429

    @pytest.mark.asyncio
    async def test_overloaded_error_is_retryable(self) -> None:
        """HTTP 529 (OverloadedError) maps to ProviderRateLimitError via APIStatusError fallback."""
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        # OverloadedError is not exported from the top-level anthropic module;
        # use APIStatusError with the correct status code to simulate it.
        e = anthropic.APIStatusError(
            message="Server overloaded",
            response=_fake_anthropic_response(529),
            body=None,
        )
        self._configure_session(session, e)
        with pytest.raises(ProviderRateLimitError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_not_found_error(self) -> None:
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        e = anthropic.NotFoundError(
            message="Model not found",
            response=_fake_anthropic_response(404),
            body=None,
        )
        self._configure_session(session, e)
        with pytest.raises(ProviderModelNotFoundError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.provider == "anthropic"

    @pytest.mark.asyncio
    async def test_request_too_large(self) -> None:
        """HTTP 413 (RequestTooLargeError) maps to ProviderContextLengthError via APIStatusError fallback."""
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        # RequestTooLargeError is not exported from the top-level anthropic module.
        e = anthropic.APIStatusError(
            message="Request too large",
            response=_fake_anthropic_response(413),
            body=None,
        )
        self._configure_session(session, e)
        with pytest.raises(ProviderContextLengthError):
            await session.stream_turn(_noop_sink)

    @pytest.mark.asyncio
    async def test_bad_request_content_filter(self) -> None:
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        e = anthropic.BadRequestError(
            message="Output blocked by content filtering policy",
            response=_fake_anthropic_response(400),
            body=None,
        )
        self._configure_session(session, e)
        with pytest.raises(ProviderContentFilterError):
            await session.stream_turn(_noop_sink)

    @pytest.mark.asyncio
    async def test_bad_request_context_length(self) -> None:
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        e = anthropic.BadRequestError(
            message="prompt is too long: 150000 tokens",
            response=_fake_anthropic_response(400),
            body=None,
        )
        self._configure_session(session, e)
        with pytest.raises(ProviderContextLengthError):
            await session.stream_turn(_noop_sink)

    @pytest.mark.asyncio
    async def test_timeout_error(self) -> None:
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        e = anthropic.APITimeoutError(request=_fake_anthropic_request())
        self._configure_session(session, e)
        with pytest.raises(ProviderTimeoutError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_internal_server_error(self) -> None:
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        e = anthropic.InternalServerError(
            message="Internal error",
            response=_fake_anthropic_response(500),
            body=None,
        )
        self._configure_session(session, e)
        with pytest.raises(ProviderStreamError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_connection_error(self) -> None:
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        e = anthropic.APIConnectionError(request=_fake_anthropic_request())
        self._configure_session(session, e)
        with pytest.raises(ProviderStreamError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_exception_chain_preserved(self) -> None:
        import anthropic  # type: ignore[import]
        session = _anthropic_session()
        original = anthropic.AuthenticationError(
            message="auth",
            response=_fake_anthropic_response(401),
            body=None,
        )
        self._configure_session(session, original)
        with pytest.raises(ProviderAuthError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.__cause__ is original
        assert exc_info.value.original_exception is original


# ---------------------------------------------------------------------------
# Gemini Provider
# ---------------------------------------------------------------------------

def _make_gemini_client_error(code: int, status: str = "", message: str = "") -> Any:
    from google.genai import errors as ge  # type: ignore[import]
    response_json: dict[str, Any] = {"code": code, "status": status, "message": message}
    return ge.ClientError(code=code, response_json=response_json)


def _make_gemini_server_error(code: int = 500) -> Any:
    from google.genai import errors as ge  # type: ignore[import]
    response_json: dict[str, Any] = {"code": code, "status": "INTERNAL", "message": "Internal error"}
    return ge.ServerError(code=code, response_json=response_json)


class _AsyncStreamRaises:
    """Async iterable that raises an exception on first iteration."""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def __aiter__(self) -> "_AsyncStreamRaises":
        return self

    async def __anext__(self) -> Any:
        raise self._exc


class TestGeminiProviderErrors:
    """Gemini SDK exceptions → ProviderError subclasses."""

    def _configure_session(self, session: GeminiProviderSession, exc: BaseException) -> None:
        session._client.aio.models.generate_content_stream = AsyncMock(  # type: ignore[attr-defined]
            side_effect=exc
        )

    def _configure_session_raises_in_stream(self, session: GeminiProviderSession, exc: BaseException) -> None:
        """Exception raised during async iteration (mid-stream)."""
        async def _raise_stream(*args: Any, **kwargs: Any) -> Any:
            return _AsyncStreamRaises(exc)

        session._client.aio.models.generate_content_stream = AsyncMock(  # type: ignore[attr-defined]
            side_effect=_raise_stream
        )

    @pytest.mark.asyncio
    async def test_unauthenticated_error(self) -> None:
        session = _gemini_session()
        exc = _make_gemini_client_error(401, "UNAUTHENTICATED", "Invalid API key")
        self._configure_session(session, exc)
        with pytest.raises(ProviderAuthError) as exc_info:
            await session.stream_turn(_noop_sink)
        err = exc_info.value
        assert err.provider == "gemini"
        assert err.http_status == 401
        assert not err.is_retryable

    @pytest.mark.asyncio
    async def test_permission_denied_error(self) -> None:
        session = _gemini_session()
        exc = _make_gemini_client_error(403, "PERMISSION_DENIED", "Permission denied")
        self._configure_session(session, exc)
        with pytest.raises(ProviderAuthError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.http_status == 403

    @pytest.mark.asyncio
    async def test_model_not_found(self) -> None:
        session = _gemini_session()
        exc = _make_gemini_client_error(404, "NOT_FOUND", "Model not found")
        self._configure_session(session, exc)
        with pytest.raises(ProviderModelNotFoundError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.provider == "gemini"

    @pytest.mark.asyncio
    async def test_rate_limit_error(self) -> None:
        session = _gemini_session()
        exc = _make_gemini_client_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded")
        self._configure_session(session, exc)
        with pytest.raises(ProviderRateLimitError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_safety_filter_error(self) -> None:
        session = _gemini_session()
        exc = _make_gemini_client_error(400, "INVALID_ARGUMENT", "The request was blocked due to safety")
        self._configure_session(session, exc)
        with pytest.raises(ProviderContentFilterError):
            await session.stream_turn(_noop_sink)

    @pytest.mark.asyncio
    async def test_server_error_is_retryable(self) -> None:
        session = _gemini_session()
        exc = _make_gemini_server_error(500)
        self._configure_session(session, exc)
        with pytest.raises(ProviderStreamError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_timeout_error(self) -> None:
        session = _gemini_session()
        self._configure_session(session, asyncio.TimeoutError())
        with pytest.raises(ProviderTimeoutError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable
        assert exc_info.value.provider == "gemini"

    @pytest.mark.asyncio
    async def test_mid_stream_rate_limit(self) -> None:
        """Rate limit raised during async iteration (mid-stream) is mapped correctly."""
        session = _gemini_session()
        exc = _make_gemini_client_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded")
        self._configure_session_raises_in_stream(session, exc)
        with pytest.raises(ProviderRateLimitError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.is_retryable

    @pytest.mark.asyncio
    async def test_exception_chain_preserved(self) -> None:
        session = _gemini_session()
        original = _make_gemini_client_error(401, "UNAUTHENTICATED", "auth")
        self._configure_session(session, original)
        with pytest.raises(ProviderAuthError) as exc_info:
            await session.stream_turn(_noop_sink)
        assert exc_info.value.__cause__ is original
        assert exc_info.value.original_exception is original
