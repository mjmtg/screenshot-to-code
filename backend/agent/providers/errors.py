"""Unified provider error hierarchy for structured exception handling."""
from typing import Optional


class ProviderError(Exception):
    """Base class for all provider errors."""

    error_category: str = "provider_error"
    is_retryable: bool = False

    def __init__(
        self,
        message: str,
        *,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        http_status: Optional[int] = None,
        original_exception: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.http_status = http_status
        self.original_exception = original_exception

    def user_message(self) -> str:
        return str(self)


class ProviderRateLimitError(ProviderError):
    error_category = "rate_limit"
    is_retryable = True


class ProviderAuthError(ProviderError):
    error_category = "auth_error"
    is_retryable = False


class ProviderModelNotFoundError(ProviderError):
    error_category = "model_not_found"
    is_retryable = False


class ProviderContentFilterError(ProviderError):
    error_category = "content_filter"
    is_retryable = False


class ProviderContextLengthError(ProviderError):
    error_category = "context_length"
    is_retryable = False


class ProviderTimeoutError(ProviderError):
    error_category = "timeout"
    is_retryable = True


class ProviderStreamError(ProviderError):
    error_category = "stream_error"
    is_retryable = True
