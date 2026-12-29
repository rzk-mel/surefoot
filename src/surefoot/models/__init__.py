"""Find the right model for a name."""

from __future__ import annotations

import os
from typing import Any

from ..errors import SurefootError
from .base import Message, Model, Reply, Request, Usage
from .prices import bill

__all__ = ["Message", "Model", "OpenAICompatible", "Reply", "Request", "Usage", "bill", "find"]

_GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai"


def __getattr__(name: str) -> Any:
    if name == "OpenAICompatible":
        from .openai import OpenAICompatible

        return OpenAICompatible
    raise AttributeError(name)


def find(model: str | Model) -> Model:
    """``claude-...``, ``gpt-...``, ``gemini-...``, ``ollama/...``, or a Model object."""
    if isinstance(model, Model):
        return model
    if not isinstance(model, str):
        raise SurefootError(f"model must be a name or a Model, not {type(model).__name__}.")
    prefix, slash, rest = model.partition("/")
    if model.startswith("claude") or (slash and prefix == "anthropic"):
        from .anthropic import Anthropic

        return Anthropic(rest if prefix == "anthropic" else model)
    from .openai import OpenAI, OpenAICompatible

    if slash and prefix == "ollama":
        base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        base = base if "//" in base else f"http://{base}"
        return OpenAICompatible(rest, f"{base}/v1", provider="Ollama")
    if slash and prefix == "openai":
        return OpenAI(rest)
    if model.startswith("gemini") or (slash and prefix == "gemini"):
        name = rest if slash else model
        return OpenAICompatible(name, _GEMINI, key="GEMINI_API_KEY", provider="Gemini")
    if model.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
        return OpenAI(model)
    raise SurefootError(
        f"Unknown model {model!r}. Use a name such as claude-sonnet-5-6, gpt-..., gemini-... or ollama/<name>, "
        "or OpenAICompatible(name, base_url) for any other server."
    )
