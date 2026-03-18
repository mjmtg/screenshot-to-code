"""Unified provider error hierarchy for the screenshot-to-code backend.

All provider implementations (OpenAI, Anthropic, Gemini) raise subclasses of
ProviderError so that callers can distinguish failure categories without
importing provider-specific SDK types.
"""
from __future__ import annotations

from typing import Optional


class ProviderError(Exception):
    """Base class for all provider errors."""

    def __init__(
        self,
        user_message: str,
        *,
        provider: str = "",
        model: str = "",
        http_status: Optional[int] = None,
        original_exception: Optional[BaseException] = None,
        is_retryable: bool = False,
    ) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.provider = provider
        self.model = model
        self.http_status = http_status
        self.original_exception = original_exception
        self.is_retryable = is_retryable

    @property
    def error_category(self) -> str:
        return type(self).__name__


class ProviderRateLimitError(ProviderError):
    """Rate limit or quota exhausted. Callers may retry after a delay."""


class ProviderAuthError(ProviderError):
    """Authentication or authorization failure."""


class ProviderModelNotFoundError(ProviderError):
    """Requested model does not exist or is not accessible with this key."""


class ProviderContentFilterError(ProviderError):
    """Request was rejected by the provider's content or safety filter."""


class ProviderContextLengthError(ProviderError):
    """Input exceeds the model's maximum context length."""


class ProviderTimeoutError(ProviderError):
    """Request timed out or the connection was interrupted."""


class ProviderStreamError(ProviderError):
    """Generic streaming failure (connection error, server error, etc.)."""
