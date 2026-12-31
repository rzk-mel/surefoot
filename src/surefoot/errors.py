"""Errors. Every message says what to do next."""

from __future__ import annotations


class SurefootError(Exception):
    """Base class of all errors raised by surefoot."""


class ModelError(SurefootError):
    """A model provider refused or failed."""

    def __init__(self, message: str, *, status: int = 0, retry: bool = False, wait: float = 0) -> None:
        super().__init__(message)
        self.status, self.retry, self.wait = status, retry, wait


class LimitReached(SurefootError):
    """A run hit max_steps, max_cost or one of its Limits."""


class NeedsApproval(SurefootError):
    """A tool wants to change something, and there is nobody to ask."""


class BadValue(SurefootError):
    """A value does not fit its type."""


class BadFile(SurefootError):
    """A file that was given with a question is damaged, or of a kind that nobody can read."""
