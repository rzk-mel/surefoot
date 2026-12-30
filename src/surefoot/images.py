"""Let an agent make pictures. An image model becomes a tool, with a limit for each run."""

from __future__ import annotations

import asyncio
import base64
import inspect
import re
import secrets
import time
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit
from weakref import WeakKeyDictionary

from . import engine
from .errors import ModelError, SurefootError
from .files import File, Handed, open_file, sniff, unpack
from .rank import _ADDRESSES, Service, _call, _GoogleService
from .tools import Tool
from .units import cost_of, used

Shape = Literal["square", "landscape", "portrait"]
_TIMEOUT = 300  # seconds for one picture


class ImageModel:
    """Makes a picture from a description, or changes one."""

    name = ""

    def check(self) -> None:
        """Raise early if it cannot be used, for example without a key."""

    def highest(self, prompt: str, size: str, source: File | None) -> float:
        """What one picture can cost at most, as far as it is known."""
        return 0

    async def make(self, prompt: str, shape: str, size: str, quality: str, source: File | None) -> bytes:
        raise NotImplementedError


class _Gemini(ImageModel):
    def __init__(self, model: str) -> None:
        address = "https://generativelanguage.googleapis.com/v1beta"
        self.name, self.service = model, _GoogleService(model, address, "GEMINI_API_KEY", "Gemini")

    def check(self) -> None:
        self.service.check()

    def highest(self, prompt: str, size: str, source: File | None) -> float:
        unit = "image" if self.name.startswith("gemini-2.5") else f"{(size or '1K').lower()} image"
        return cost_of(self.name, 1, unit)

    async def make(self, prompt: str, shape: str, size: str, quality: str, source: File | None) -> bytes:
        old = self.name.startswith("gemini-2.5")  # it knows only one size
        look: dict[str, Any] = {"aspectRatio": {"square": "1:1", "landscape": "3:2", "portrait": "2:3"}[shape]}
        size = size.upper() or "1K"
        if not old:
            look["imageSize"] = "512" if size == "0.5K" else size
        parts: list[dict[str, Any]] = [{"text": prompt}]
        if source:
            data = base64.b64encode(source.data).decode()
            parts.insert(0, {"inlineData": {"mimeType": source.type, "data": data}})
        config = {"responseModalities": ["IMAGE"], "imageConfig": look}
        body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": config}
        got = await self.service.ask(f"/models/{self.name}:generateContent", body)
        found = (got.get("candidates") or [{}])[0]
        answer = (found.get("content") or {}).get("parts") or []
        used(self.name, 1, "image" if old else f"{size.lower()} image")
        for part in answer:
            if "inlineData" in part and not part.get("thought"):
                return base64.b64decode(part["inlineData"]["data"])
        why = (got.get("promptFeedback") or {}).get("blockReason") or found.get("finishReason") or "no reason given"
        raise ModelError(f"{self.name} made no picture ({why}).")


class _OpenAI(ImageModel):
    def __init__(self, model: str) -> None:
        self.name, self.service = model, Service(model, *_ADDRESSES["openai"])

    def check(self) -> None:
        self.service.check()

    def highest(self, prompt: str, size: str, source: File | None) -> float:
        given = cost_of(self.name, 10_000, "input image token") if source else 0
        return cost_of(self.name, 10_000, "image token") + cost_of(self.name, len(prompt), "text token") + given

    async def make(self, prompt: str, shape: str, size: str, quality: str, source: File | None) -> bytes:
        pixels = {"square": "1024x1024", "landscape": "1536x1024", "portrait": "1024x1536"}[shape]
        if size and size.upper() != "1K":
            if not re.fullmatch(r"\d+x\d+", size):
                raise SurefootError(f'{self.name} takes size="1K" or pixels such as "1536x864", not {size!r}.')
            pixels = size
        body: dict[str, Any] = {"model": self.name, "prompt": prompt, "size": pixels, "output_format": "png"}
        body["quality"] = quality or "medium"  # without it the service chooses, and the price is a surprise
        if source:
            address = f"data:{source.type};base64,{base64.b64encode(source.data).decode()}"
            body["images"] = [{"image_url": address}]
        got = await self.service.ask("/images/edits" if source else "/images/generations", body)
        usage = got.get("usage") or {}
        given = usage.get("input_tokens_details") or {}
        used(self.name, usage.get("output_tokens", 0), "image token")
        if given.get("image_tokens"):
            used(self.name, given["image_tokens"], "input image token")
        used(self.name, given.get("text_tokens", 0), "text token")
        return base64.b64decode(got["data"][0]["b64_json"])


class _FluxService(Service):
    def headers(self) -> dict[str, str]:
        return {"x-key": self.key()}


class _Flux(ImageModel):
    def __init__(self, model: str) -> None:
        self.name = model
        self.service = _FluxService(model, "https://api.bfl.ai/v1", "BFL_API_KEY", "Black Forest Labs")

    def check(self) -> None:
        self.service.check()

    def highest(self, prompt: str, size: str, source: File | None) -> float:
        given = cost_of(self.name, 4, "reference megapixel") if source else 0
        return cost_of(self.name, 5 if size.upper() == "2K" else 2, "megapixel") + given

    async def make(self, prompt: str, shape: str, size: str, quality: str, source: File | None) -> bytes:
        factor = {"": 1, "1K": 1, "2K": 2}.get(size.upper())
        if factor is None:
            raise SurefootError(f'{self.name} takes size="1K" or "2K", not {size!r}.')
        width, height = {"square": (1024, 1024), "landscape": (1248, 832), "portrait": (832, 1248)}[shape]
        body: dict[str, Any] = {"prompt": prompt, "width": width * factor, "height": height * factor}
        body["output_format"] = "png"
        if source:
            body["input_image"] = base64.b64encode(source.data).decode()
        got = await self.service.ask(f"/{self.name}", body)
        area = got.get("output_mp") or width * height * factor**2 / 1_048_576
        used(self.name, area, "megapixel")
        if source:
            used(self.name, got.get("input_mp") or 1, "reference megapixel")
        until = time.monotonic() + _TIMEOUT
        while time.monotonic() < until:
            await asyncio.sleep(0.5)
            now = await self.service.fetch(self._own(got["polling_url"]), with_key=True)
            state = now.json()
            if state.get("status") == "Ready":
                # The address stops working after ten minutes, so the picture is fetched now.
                return bytes((await self.service.fetch(self._own(state["result"]["sample"]), with_key=False)).content)
            if state.get("status") not in ("Pending", "Queued", "Processing", "Task not found", "Reasoning"):
                raise ModelError(f"{self.name} made no picture ({state.get('status')}).")
        raise ModelError(f"{self.name} was not done after {_TIMEOUT} seconds.")

    @staticmethod
    def _own(address: str) -> str:
        """The answer names the next address. The key must not go anywhere else."""
        parts = urlsplit(address)
        host = parts.hostname or ""
        if parts.scheme != "https" or not (host == "bfl.ai" or host.endswith(".bfl.ai")):
            raise ModelError(f"Black Forest Labs named an address that is not its own: {host}")
        return address


class _OwnImage(ImageModel):
    """A function: gets the description, and by name also shape, size, quality and source if it has them."""

    def __init__(self, function: Callable[..., Any]) -> None:
        self.function, self.name = function, getattr(function, "__name__", type(function).__name__)

    async def make(self, prompt: str, shape: str, size: str, quality: str, source: File | None) -> bytes:
        offers = {"shape": shape, "size": size, "quality": quality, "source": source}
        takes = inspect.signature(self.function).parameters
        if source and "source" not in takes:
            raise SurefootError(f"{self.name} cannot change pictures.")
        extra = {k: v for k, v in offers.items() if k in takes}

        def work(text: str) -> Any:
            return self.function(text, **extra)

        if inspect.iscoroutinefunction(self.function):
            return open_file(await self.function(prompt, **extra)).data
        return open_file(await _call(work, prompt)).data


def find_image_model(model: str | Callable[..., Any]) -> ImageModel:
    """``gemini-...-image``, ``gpt-image-...``, ``flux-2-...``, or a function."""
    if callable(model):
        return _OwnImage(model)
    name = model.rpartition("/")[2]
    if name.startswith("gemini"):
        return _Gemini(name)
    if name.startswith("gpt-image"):
        return _OpenAI(name)
    if name.startswith("flux-2"):
        return _Flux(name)
    raise SurefootError(
        f"Unknown image model {model!r}. Use a name such as gemini-3.1-flash-image, gpt-image-2.6-flare or "
        "flux-2-pro, or your own function that gets a description and returns the bytes of a picture."
    )


def image_tool(
    model: str | Callable[..., Any] | list[str | Callable[..., Any]],
    *,
    limit: int = 4,
    folder: str | Path = "images",
    size: str = "",
    quality: str = "",
    look: bool = False,
    ask: bool = False,
    name: str = "make_image",
    description: str = "",
) -> Tool:
    """A tool that makes and changes pictures.

    Args:
        model: ``gemini-3.1-flash-image``, ``gpt-image-2.6-flare``, ``flux-2-pro``, your own function, or a list with
            spares for when the first one is busy.
        limit: The most pictures in one run, also counting those of agents that work for this one.
        folder: Where the pictures are saved. ``result.files`` has them, too.
        size: ``"1K"``, ``"2K"`` or what else the model offers. Larger pictures cost more.
        quality: For models of OpenAI: ``"low"``, ``"medium"``, ``"high"``. Medium if left out.
        look: Show each picture to the agent, so that it can judge its work. Costs tokens.
        ask: Ask a person before each picture.
    """
    if limit < 1:
        raise SurefootError("limit must be at least 1.")
    models = [find_image_model(m) for m in (model if isinstance(model, list) else [model])]
    return _ImageTool(models, limit, Path(folder), size, quality, look, ask, name, description)


class _ImageTool(Tool):
    def __init__(
        self, models: list[ImageModel], limit: int, folder: Path, size: str, quality: str, look: bool, ask: bool,
        name: str, description: str,
    ) -> None:  # fmt: skip
        self.models, self.limit, self.folder = models, limit, folder
        self.counts: WeakKeyDictionary[engine.Run, int] = WeakKeyDictionary()

        async def make_image(prompt: str, shape: Shape = "square", change: str = "") -> Handed:
            """Make a picture from a description, or change one.

            Args:
                prompt: What the picture shows, in detail: subject, style, light, colors, and any words in it.
                shape: The format of the picture.
                change: The name of a picture from this conversation. Then prompt says what should be different.
            """
            run = engine.current.get()
            source = _known(run, change, folder) if change else None
            self._count(run)
            data = await self._make(prompt, shape, size, quality, source, run)
            kind = sniff(data)
            if not kind.startswith("image/"):
                raise ModelError("The image model returned something that is not a picture.")
            file = File(data, f"{_slug(prompt)}-{secrets.token_hex(4)}")
            file.name += Path(file.key).suffix
            path = await asyncio.to_thread(_save, file, folder)
            return Handed(f"The picture {file.name} is ready. It is saved as {path.as_posix()}.", [file], look)

        super().__init__(make_image, name=name, description=description, effect="write", ask=ask, repeat=True)

    def check(self, user: Any) -> None:
        for model in self.models:
            model.check()

    def _count(self, run: engine.Run | None) -> None:
        if run is None:
            return
        while run.above:
            run = run.above
        if self.counts.get(run, 0) >= self.limit:
            raise SurefootError(f"This run may make {self.limit} pictures, and they are used up. Work with those.")
        self.counts[run] = self.counts.get(run, 0) + 1

    async def _make(
        self, prompt: str, shape: str, size: str, quality: str, source: File | None, run: engine.Run | None
    ) -> bytes:
        if run and run.masking:
            if source and run.masking.files is not True:
                raise SurefootError("Private data in pictures cannot be hidden. Mask(files=True) allows to send them.")
            await run.masking.learn(prompt)
            prompt = run.masking.hide(prompt)
        for turn, model in enumerate(self.models, 1):
            try:
                async with run.paying(model.highest(prompt, size, source)) if run else nullcontext():
                    return await model.make(prompt, shape, size, quality, source)
            except ModelError as error:
                if turn == len(self.models):
                    raise
                if run:
                    data = {"error": str(error), "action": "next image model"}
                    run.note("retry", model.name, data, line=f"  {error} -> next image model")
        raise AssertionError("unreachable")


def _known(run: engine.Run | None, name: str, folder: Path) -> File:
    """A picture that was given to this run or made in it, or an earlier one of the conversation."""
    here = run
    while here:
        for file in reversed(here.files):
            if file.name == name:
                return file
        for message in here.messages:
            for packed in message.get("files", ()):
                if packed["name"] == name:
                    return unpack(packed)
        here = here.above
    path = folder / name
    # Names of made pictures have a random part, so nobody finds those of others by guessing.
    if re.fullmatch(r"[a-z0-9-]*-[0-9a-f]{8}\.[a-z]{3}", name) and path.is_file():
        return open_file(path)
    raise SurefootError(f"There is no picture {name!r} in this conversation.")


def _save(file: File, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return file.save(folder / file.name)


def _slug(text: str) -> str:
    return "-".join(re.findall(r"[a-z0-9]+", text.lower())[:5])[:40] or "image"
