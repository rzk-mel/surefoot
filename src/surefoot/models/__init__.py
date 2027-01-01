"""Find the right model for a name."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from typing import Any

from ..errors import SurefootError
from .base import Message, Model, Reply, Request, Usage
from .prices import bill

__all__ = [
    "Azure", "Bedrock", "Message", "Model", "OpenAICompatible", "Reply", "Request", "Usage", "Use", "bill", "find",
]  # fmt: skip


# Address, environment variable with the key, and name. All of them speak the format of OpenAI.
_OTHERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "Gemini"),
    "mistral": ("https://api.mistral.ai/v1", "MISTRAL_API_KEY", "Mistral"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY", "DeepSeek"),
    "xai": ("https://api.x.ai/v1", "XAI_API_KEY", "xAI"),
    "moonshot": ("https://api.moonshot.ai/v1", "MOONSHOT_API_KEY", "Moonshot"),
    "zai": ("https://api.z.ai/api/paas/v4", "ZAI_API_KEY", "ZAI"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "Groq"),
    "cerebras": ("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY", "Cerebras"),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY", "Together"),
    "fireworks": ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY", "Fireworks"),
    "huggingface": ("https://router.huggingface.co/v1", "HF_TOKEN", "HuggingFace"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "OpenRouter"),
}


def __getattr__(name: str) -> Any:
    if name == "OpenAICompatible":
        from .openai import OpenAICompatible

        return OpenAICompatible
    if name in ("Azure", "Bedrock"):
        from . import clouds

        return getattr(clouds, name)
    raise AttributeError(name)


def Use(model: str | Model, /, *, headers: Mapping[str, str] | None = None, **options: Any) -> Model:
    """A model with fields for its API that only this one gets, also as one of several:

    ``Agent(model=[Use("claude-sonnet-5-6", thinking={"type": "adaptive"}), Use("gpt-6-luna", reasoning={...})])``

    They are passed on unchanged, and come before the ``options`` of the agent. ``headers`` are for its requests, such
    as ``{"anthropic-beta": "..."}``.
    """
    from .base import HttpModel

    made = copy.copy(find(model))
    made.options = {**made.options, **options}
    if headers:
        if not isinstance(made, HttpModel):
            raise SurefootError(f"{made.name} gets no requests, so it has no headers.")
        if wrong := [k for k, v in headers.items() if not isinstance(v, str)]:
            raise SurefootError(f"The header {wrong[0]} needs a text.")
        made.more_headers = {**made.more_headers, **headers}
    return made


def find(model: str | Model) -> Model:
    """``claude-...``, ``gpt-...``, ``gemini-...``, ``ollama/...``, ``mistral/...`` and others, or a Model object."""
    if isinstance(model, Model):
        return model
    if not isinstance(model, str):
        raise SurefootError(f"model must be a name or a Model, not {type(model).__name__}.")
    prefix, slash, rest = model.partition("/")
    if model.startswith("claude") or (slash and prefix == "anthropic"):
        from .anthropic import Anthropic

        return Anthropic(rest if prefix == "anthropic" else model)
    if slash and prefix in ("bedrock", "azure"):
        from .clouds import Azure, Bedrock

        return Bedrock(rest) if prefix == "bedrock" else Azure(rest)
    from .openai import OpenAI, OpenAICompatible

    if slash and prefix == "ollama":
        base = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        base = base if "//" in base else f"http://{base}"
        return OpenAICompatible(rest, f"{base}/v1", provider="Ollama")
    if slash and prefix == "openai":
        return OpenAI(rest)
    if model.startswith("gemini") and not slash:
        prefix, slash, rest = "gemini", "/", model
    if slash and prefix in _OTHERS:
        address, key, name = _OTHERS[prefix]
        return OpenAICompatible(rest, address, key=key, provider=name)
    if model.startswith(("gpt-", "o1", "o3", "o4", "chatgpt")):
        return OpenAI(model)
    raise SurefootError(
        f"Unknown model {model!r}. Use a name such as claude-sonnet-5-6, gpt-..., gemini-... or ollama/<name>, "
        f"one that starts with {', '.join(f'{p}/' for p in [*_OTHERS, 'bedrock', 'azure'])} "
        "or OpenAICompatible(name, base_url) for any other server."
    )
