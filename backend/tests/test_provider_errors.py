# pyright: reportAttributeAccessIssue=false
# pyright: reportUnknownVariableType=false
"""Tests for the provider error hierarchy and provider error mapping."""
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


# ---------------------------------------------------------------------------
# Error hierarchy tests
# ---------------------------------------------------------------------------

def test_provider_error_is_exception() -> None:
    err = ProviderError("oops")
    assert isinstance(err, Exception)


def test_provider_error_fields() -> None:
    orig = ValueError("orig")
    err = ProviderError(
        "msg",
        provider="openai",
        model="gpt-4",
        http_status=500,
        original_exception=orig,
    )
    assert str(err) == "msg"
    assert err.provider == "openai"
    assert err.model == "gpt-4"
    assert err.http_status == 500
    assert err.original_exception is orig


def test_subclass_categories() -> None:
    assert ProviderRateLimitError.error_category == "rate_limit"
    assert ProviderRateLimitError.is_retryable is True

    assert ProviderAuthError.error_category == "auth_error"
    assert ProviderAuthError.is_retryable is False

    assert ProviderModelNotFoundError.error_category == "model_not_found"
    assert ProviderModelNotFoundError.is_retryable is False

    assert ProviderContentFilterError.error_category == "content_filter"
    assert ProviderContentFilterError.is_retryable is False

    assert ProviderContextLengthError.error_category == "context_length"
    assert ProviderContextLengthError.is_retryable is False

    assert ProviderTimeoutError.error_category == "timeout"
    assert ProviderTimeoutError.is_retryable is True

    assert ProviderStreamError.error_category == "stream_error"
    assert ProviderStreamError.is_retryable is True


def test_all_subclasses_inherit_provider_error() -> None:
    for cls in [
        ProviderRateLimitError,
        ProviderAuthError,
        ProviderModelNotFoundError,
        ProviderContentFilterError,
        ProviderContextLengthError,
        ProviderTimeoutError,
        ProviderStreamError,
    ]:
        err = cls("test", provider="p", model="m")
        assert isinstance(err, ProviderError)
        assert err.user_message() == "test"


# ---------------------------------------------------------------------------
# OpenAI provider error mapping tests
# ---------------------------------------------------------------------------

class TestOpenAIErrorMapping:
    """Tests that OpenAIProviderSession maps SDK exceptions to custom types."""

    def _make_session(self, fake_responses: object) -> object:
        from unittest.mock import MagicMock
        from agent.providers.openai import OpenAIProviderSession
        from llm import Llm

        client = MagicMock()
        client.responses = fake_responses
        client.close = MagicMock(return_value=None)
        tools: list = []
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        return OpenAIProviderSession(client=client, model=Llm.GPT_4_1_2025_04_14, prompt_messages=messages, tools=tools)  # type: ignore[arg-type]

    async def _run(self, session: object) -> None:
        async def noop(_: object) -> None:
            pass
        from agent.providers.openai import OpenAIProviderSession
        assert isinstance(session, OpenAIProviderSession)
        await session.stream_turn(noop)

    async def test_auth_error(self) -> None:
        from agent.providers.openai import OpenAIAuthenticationError as OAIAuthError
        from unittest.mock import AsyncMock, MagicMock

        fake = MagicMock()
        exc = OAIAuthError.__new__(OAIAuthError)
        exc.status_code = 401
        exc.message = "bad key"
        exc.body = {}
        fake.create = AsyncMock(side_effect=exc)

        session = self._make_session(fake)
        with pytest.raises(ProviderAuthError) as info:
            await self._run(session)
        assert info.value.http_status == 401
        assert info.value.provider == "openai"
        assert info.value.__cause__ is exc

    async def test_rate_limit_error(self) -> None:
        from agent.providers.openai import OpenAIRateLimitError as OAIRateLimitError
        from unittest.mock import AsyncMock, MagicMock

        fake = MagicMock()
        exc = OAIRateLimitError.__new__(OAIRateLimitError)
        exc.status_code = 429
        exc.message = "rate limit"
        exc.body = {}
        fake.create = AsyncMock(side_effect=exc)

        session = self._make_session(fake)
        with pytest.raises(ProviderRateLimitError) as info:
            await self._run(session)
        assert info.value.is_retryable is True

    async def test_not_found_error(self) -> None:
        from agent.providers.openai import OpenAINotFoundError as OAINotFoundError
        from unittest.mock import AsyncMock, MagicMock

        fake = MagicMock()
        exc = OAINotFoundError.__new__(OAINotFoundError)
        exc.status_code = 404
        exc.message = "no model"
        exc.body = {}
        fake.create = AsyncMock(side_effect=exc)

        session = self._make_session(fake)
        with pytest.raises(ProviderModelNotFoundError):
            await self._run(session)

    async def test_timeout_error(self) -> None:
        from agent.providers.openai import OpenAIAPITimeoutError as OAITimeoutError
        from unittest.mock import AsyncMock, MagicMock

        fake = MagicMock()
        exc = OAITimeoutError.__new__(OAITimeoutError)
        fake.create = AsyncMock(side_effect=exc)

        session = self._make_session(fake)
        with pytest.raises(ProviderTimeoutError) as info:
            await self._run(session)
        assert info.value.is_retryable is True

    async def test_context_length_error(self) -> None:
        from agent.providers.openai import OpenAIBadRequestError as OAIBadRequestError
        from unittest.mock import AsyncMock, MagicMock

        fake = MagicMock()
        exc = OAIBadRequestError.__new__(OAIBadRequestError)
        exc.status_code = 400
        exc.message = "context length exceeded"
        exc.body = {"message": "context length exceeded"}
        fake.create = AsyncMock(side_effect=exc)

        session = self._make_session(fake)
        with pytest.raises(ProviderContextLengthError):
            await self._run(session)

    async def test_generic_api_status_error(self) -> None:
        from agent.providers.openai import OpenAIAPIStatusError as OAIInternalServerError
        from unittest.mock import AsyncMock, MagicMock

        fake = MagicMock()
        exc = OAIInternalServerError.__new__(OAIInternalServerError)
        exc.status_code = 500
        exc.message = "server error"
        exc.body = {}
        fake.create = AsyncMock(side_effect=exc)

        session = self._make_session(fake)
        with pytest.raises(ProviderStreamError) as info:
            await self._run(session)
        assert info.value.http_status == 500


# ---------------------------------------------------------------------------
# Anthropic provider error mapping tests
# ---------------------------------------------------------------------------

class TestAnthropicErrorMapping:
    """Tests that AnthropicProviderSession maps SDK exceptions to custom types."""

    def _make_session(self, stream_context: object) -> object:
        from unittest.mock import MagicMock
        from agent.providers.anthropic.provider import AnthropicProviderSession
        from llm import Llm

        client = MagicMock()
        client.messages.stream.return_value = stream_context
        client.close = MagicMock(return_value=None)
        tools: list = []
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
        return AnthropicProviderSession(client=client, model=Llm.CLAUDE_SONNET_4_6, prompt_messages=messages, tools=tools)

    async def _run(self, session: object) -> None:
        async def noop(_: object) -> None:
            pass
        from agent.providers.anthropic.provider import AnthropicProviderSession
        assert isinstance(session, AnthropicProviderSession)
        await session.stream_turn(noop)

    def _make_raising_stream_ctx(self, exc: Exception) -> object:
        """Return an async context manager that raises exc on __aenter__."""
        from unittest.mock import AsyncMock, MagicMock

        ctx = MagicMock()
        ctx.__aenter__ = AsyncMock(side_effect=exc)
        ctx.__aexit__ = AsyncMock(return_value=False)
        return ctx

    async def test_auth_error(self) -> None:
        from agent.providers.anthropic.provider import AnthropicAuthenticationError as AntAuthError

        exc = AntAuthError.__new__(AntAuthError)
        exc.status_code = 401
        exc.message = "bad key"
        exc.body = {}
        ctx = self._make_raising_stream_ctx(exc)
        session = self._make_session(ctx)
        with pytest.raises(ProviderAuthError) as info:
            await self._run(session)
        assert info.value.http_status == 401

    async def test_rate_limit_error(self) -> None:
        from agent.providers.anthropic.provider import AnthropicRateLimitError as AntRateLimitError

        exc = AntRateLimitError.__new__(AntRateLimitError)
        exc.status_code = 429
        exc.message = "rate limit"
        exc.body = {}
        ctx = self._make_raising_stream_ctx(exc)
        session = self._make_session(ctx)
        with pytest.raises(ProviderRateLimitError) as info:
            await self._run(session)
        assert info.value.is_retryable is True

    async def test_not_found_error(self) -> None:
        from agent.providers.anthropic.provider import AnthropicNotFoundError as AntNotFoundError

        exc = AntNotFoundError.__new__(AntNotFoundError)
        exc.status_code = 404
        exc.message = "not found"
        exc.body = {}
        ctx = self._make_raising_stream_ctx(exc)
        session = self._make_session(ctx)
        with pytest.raises(ProviderModelNotFoundError):
            await self._run(session)

    async def test_timeout_error(self) -> None:
        from agent.providers.anthropic.provider import AnthropicAPITimeoutError as AntTimeoutError

        exc = AntTimeoutError.__new__(AntTimeoutError)
        ctx = self._make_raising_stream_ctx(exc)
        session = self._make_session(ctx)
        with pytest.raises(ProviderTimeoutError):
            await self._run(session)

    async def test_permission_denied_is_auth_error(self) -> None:
        from agent.providers.anthropic.provider import AnthropicPermissionDeniedError as AntPermissionDeniedError

        exc = AntPermissionDeniedError.__new__(AntPermissionDeniedError)
        exc.status_code = 403
        exc.message = "forbidden"
        exc.body = {}
        ctx = self._make_raising_stream_ctx(exc)
        session = self._make_session(ctx)
        with pytest.raises(ProviderAuthError):
            await self._run(session)

    async def test_generic_api_status_error(self) -> None:
        from agent.providers.anthropic.provider import AnthropicAPIStatusError as AntInternalServerError

        exc = AntInternalServerError.__new__(AntInternalServerError)
        exc.status_code = 500
        exc.message = "server error"
        exc.body = {}
        ctx = self._make_raising_stream_ctx(exc)
        session = self._make_session(ctx)
        with pytest.raises(ProviderStreamError):
            await self._run(session)


# ---------------------------------------------------------------------------
# Gemini provider error mapping tests
# ---------------------------------------------------------------------------

class TestGeminiErrorMapping:
    """Tests that _map_gemini_error produces the right custom exception types."""

    def _map(self, code: int, status: str, message: str = "") -> ProviderError:
        from unittest.mock import MagicMock
        from agent.providers.gemini import _map_gemini_error, genai_errors

        exc = MagicMock(spec=genai_errors.APIError)
        exc.code = code
        exc.status = status
        exc.message = message
        return _map_gemini_error(exc, "gemini", "gemini-pro")

    def test_auth_permission_denied(self) -> None:
        err = self._map(403, "PERMISSION_DENIED")
        assert isinstance(err, ProviderAuthError)
        assert err.provider == "gemini"

    def test_auth_unauthenticated(self) -> None:
        err = self._map(401, "UNAUTHENTICATED")
        assert isinstance(err, ProviderAuthError)

    def test_rate_limit(self) -> None:
        err = self._map(429, "RESOURCE_EXHAUSTED")
        assert isinstance(err, ProviderRateLimitError)
        assert err.is_retryable is True

    def test_not_found(self) -> None:
        err = self._map(404, "NOT_FOUND")
        assert isinstance(err, ProviderModelNotFoundError)

    def test_deadline_exceeded(self) -> None:
        err = self._map(504, "DEADLINE_EXCEEDED")
        assert isinstance(err, ProviderTimeoutError)

    def test_context_length(self) -> None:
        err = self._map(400, "INVALID_ARGUMENT", "context length exceeded")
        assert isinstance(err, ProviderContextLengthError)

    def test_generic_server_error(self) -> None:
        err = self._map(500, "INTERNAL")
        assert isinstance(err, ProviderStreamError)
