"""Send pictures only to models that can see them, and say so when a picture was left out."""

from __future__ import annotations

import re
import warnings
from collections.abc import AsyncIterator, Iterator
from dataclasses import replace
from typing import Any
from weakref import WeakSet

from .batches import ask
from .errors import ModelError
from .files import PDF
from .models import Model
from .models.base import Reply, Request

_blind: WeakSet[Model] = WeakSet()  # have refused a picture and then answered without it
_ABOUT_PICTURES = re.compile(r"image|vision|visual|multi-?modal|picture|unknown variant|must be a string", re.I)


async def stream(model: Model, request: Request) -> AsyncIterator[str | Reply]:
    """Like ``model.stream``. Pictures out of a document are left out if the model cannot see, but its text goes on.

    Pictures that the user has given are never left out without an error.
    """
    if not any(m.get("files") for m in request.messages):
        async for item in ask(model, request):
            yield item
        return
    if model in _blind or await model.sees() is False:
        if name := next((f["name"] for f in _files(request) if not _can_go(model, f)), ""):
            raise ModelError(f"{model.name} cannot see pictures, so it cannot use {name}. Choose a model that can.")
        request = _without(model, request)
    elif any(_can_go(model, f) for f in _files(request)):
        begun = False
        try:
            async for item in ask(model, request):
                begun = True
                yield item
            return
        except ModelError as error:
            if begun or error.retry or error.status not in (400, 404, 415, 422, 500, 501):
                raise
            about = _ABOUT_PICTURES.search(str(error))
            if not about and error.status in (404, 500, 501):
                raise
            request = _without(model, request)
            async for item in ask(model, request):
                if about:
                    _blind.add(model)
                yield item
            return
    async for item in ask(model, request):
        yield item


def _files(request: Request) -> Iterator[dict[str, Any]]:
    for m in request.messages:
        yield from m.get("files") or ()


def _can_go(model: Model, file: dict[str, Any]) -> bool:
    """Whether the message still makes sense without the picture."""
    return bool(file.get("part")) or (file["type"] == PDF and not model.takes_pdf)


def _without(model: Model, request: Request) -> Request:
    messages, left = [], []
    for m in request.messages:
        gone = [f for f in m.get("files") or () if f.get("part")]
        rest = [f | {"words": True} if f["type"] == PDF else f for f in m.get("files") or () if not f.get("part")]
        left += [f["name"] for f in [*gone, *(f for f in rest if f.get("words"))]]
        if gone or rest:
            names = ", ".join(f.get("label") or f["name"] for f in gone)
            note = f"\n[You cannot see these pictures: {names}]" if gone else ""
            m = {**m, "files": rest, "text": m["text"] + note}
            if not rest:
                m.pop("files")
        messages.append(m)
    warnings.warn(
        f"{model.name} cannot see pictures, so it only got the text of the documents. Left out: "
        f"{', '.join(left[:5])}{' and more' if len(left) > 5 else ''}. Choose a model that can see.",
        stacklevel=2,
    )
    return replace(request, messages=messages)
