"""Where providers answer many questions together: within a day, for half the price."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from ..errors import ModelError
from .base import Reply, Request

if TYPE_CHECKING:
    from .anthropic import Anthropic
    from .openai import OpenAI, OpenAICompatible

_NEVER = 400  # a status for "it is of no use to ask again"


@dataclass
class State:
    """How a batch stands."""

    over: bool
    failed: str = ""  # why nothing of it was done
    full: bool = False  # there is no room for it now
    files: list[str] = field(default_factory=list)  # with the answers


@dataclass
class Line:
    """One answer: the body, or an error."""

    body: dict[str, Any] | None
    error: str = ""
    status: int = 0
    retry: bool = False


class Place:
    """The batches of one model. ``handle`` stands for the questions after they were sent there."""

    most = 50_000  # questions in one batch
    size = 90_000_000  # and bytes

    def __init__(self, model: Any) -> None:
        self.model = model
        self.id = f"{type(self).__name__} {model.base_url} {model.key_name} {model.model}"

    def body(self, request: Request) -> dict[str, Any]:
        body: dict[str, Any] = self.model.body(request)
        return {k: v for k, v in body.items() if k not in ("stream", "stream_options")}

    def line(self, id: str, body: dict[str, Any]) -> dict[str, Any]:
        """How one question is written down."""
        raise NotImplementedError

    async def read(self, body: dict[str, Any], request: Request) -> Reply:
        raise NotImplementedError

    async def bring(self, label: str, lines: list[str]) -> str:
        """Send the questions there. It costs nothing yet, and may happen twice. Returns the handle."""
        return ""

    async def begin(self, label: str, handle: str, lines: list[str]) -> str:
        """Start the work, which costs money. Returns the id of the batch."""
        raise NotImplementedError

    async def find(self, handle: str, count: int, since: float) -> list[str]:
        """Batches that may be the one of which nobody knows whether it has begun."""
        raise NotImplementedError

    async def state(self, id: str) -> State:
        raise NotImplementedError

    async def answers(self, id: str, state: State) -> dict[str, Line]:
        raise NotImplementedError

    async def forget(self, id: str, handle: str) -> None:
        """Delete the questions and answers there."""


def _objects(text: str) -> Iterable[dict[str, Any]]:
    for line in text.split("\n"):  # and not splitlines(), which also splits at letters that JSON allows in a text
        if line.strip():
            yield json.loads(line)


class AnthropicPlace(Place):
    model: Anthropic
    most = 100_000

    def body(self, request: Request) -> dict[str, Any]:
        body = super().body(request)
        # What is written to the cache is gone before the next question is asked, and writing costs more than reading.
        if "cache_control" not in request.options:
            body.pop("cache_control", None)
        return body

    def line(self, id: str, body: dict[str, Any]) -> dict[str, Any]:
        return {"custom_id": id, "params": body}

    async def read(self, body: dict[str, Any], request: Request) -> Reply:
        return self.model.read(body)

    def _at(self, rest: str = "") -> str:
        return f"{self.model.base_url}/messages/batches{rest}"

    async def begin(self, label: str, handle: str, lines: list[str]) -> str:
        content = f'{{"requests": [{", ".join(lines)}]}}'.encode()
        headers = {"Content-Type": "application/json"}
        made = await self.model.send("POST", self._at(), headers, content=content)
        return str(made.json()["id"])

    async def find(self, handle: str, count: int, since: float) -> list[str]:
        found: list[str] = []
        after = ""
        while True:
            page = (await self.model.send("GET", self._at(f"?limit=100{after}"))).json()
            for batch in page["data"]:
                if dt.datetime.fromisoformat(batch["created_at"]).timestamp() < since:
                    return found
                if sum(batch["request_counts"].values()) == count:
                    found.append(str(batch["id"]))
            if not page.get("has_more"):
                return found
            after = f"&after_id={quote(page['last_id'])}"

    async def state(self, id: str) -> State:
        batch = (await self.model.send("GET", self._at(f"/{id}"))).json()
        return State(batch["processing_status"] == "ended")

    async def answers(self, id: str, state: State) -> dict[str, Line]:
        text = (await self.model.send("GET", self._at(f"/{id}/results"))).content.decode()
        return {o["custom_id"]: self._line(o["result"]) for o in _objects(text)}

    @staticmethod
    def _line(result: dict[str, Any]) -> Line:
        if result["type"] == "succeeded":
            return Line(result["message"])
        if result["type"] != "errored":
            late = result["type"] == "expired"
            return Line(None, f"the question was {result['type']} before it was answered", 0, late)
        error = result.get("error") or {}
        error = error.get("error") or error
        wrong = error.get("type") in ("invalid_request_error", "authentication_error", "permission_error",
                                      "not_found_error", "request_too_large", "billing_error")  # fmt: skip
        return Line(None, error.get("message", "unknown error"), _NEVER if wrong else 500, not wrong)

    async def forget(self, id: str, handle: str) -> None:
        await self.model.send("DELETE", self._at(f"/{id}"))


class OpenAIPlace(Place):
    """OpenAI, and everybody with the same addresses."""

    model: OpenAI | OpenAICompatible

    def __init__(self, model: OpenAI | OpenAICompatible, path: str) -> None:
        super().__init__(model)
        self.path = path

    def line(self, id: str, body: dict[str, Any]) -> dict[str, Any]:
        return {"custom_id": id, "method": "POST", "url": self.path, "body": body}

    async def read(self, body: dict[str, Any], request: Request) -> Reply:
        made = self.model.read(body, request)
        return made if isinstance(made, Reply) else await made

    def _at(self, rest: str) -> str:
        return f"{self.model.base_url}/{rest}"

    async def bring(self, label: str, lines: list[str]) -> str:
        file = (f"{label}.jsonl", "\n".join(lines).encode(), "application/jsonl")
        made = await self.model.send("POST", self._at("files"), data={"purpose": "batch"}, files={"file": file})
        return str(made.json()["id"])

    async def begin(self, label: str, handle: str, lines: list[str]) -> str:
        body = {"input_file_id": handle, "endpoint": self.path, "completion_window": "24h"}
        return str((await self.model.send("POST", self._at("batches"), json=body)).json()["id"])

    async def find(self, handle: str, count: int, since: float) -> list[str]:
        after = ""
        while True:
            page = (await self.model.send("GET", self._at(f"batches?limit=100{after}"))).json()
            batches = page.get("data") or []
            for batch in batches:
                if batch.get("input_file_id") == handle:
                    return [str(batch["id"])]
            if not page.get("has_more") or not batches or (batches[-1].get("created_at") or since) < since:
                return []
            after = f"&after={quote(batches[-1]['id'])}"

    async def state(self, id: str) -> State:
        batch = (await self.model.send("GET", self._at(f"batches/{id}"))).json()
        files = [f for f in (batch.get("output_file_id"), batch.get("error_file_id")) if f]
        if batch["status"] != "failed":
            return State(batch["status"] in ("completed", "expired", "cancelled"), files=files)
        errors = (batch.get("errors") or {}).get("data") or [{}]
        why = "; ".join(str(e.get("message") or e.get("code") or "unknown error") for e in errors[:3])
        return State(True, why, any("limit" in str(e.get("code")) for e in errors))

    async def answers(self, id: str, state: State) -> dict[str, Line]:
        return {o["custom_id"]: self._line(o) for f in state.files for o in _objects(await self._file(f))}

    async def _file(self, file: str) -> str:
        return (await self.model.send("GET", self._at(f"files/{file}/content"))).content.decode()

    @staticmethod
    def _line(given: dict[str, Any]) -> Line:
        response, error = given.get("response") or {}, given.get("error")
        status, body = response.get("status_code") or 200, response.get("body") or {}
        if status == 200 and not error and body:
            return Line(body)
        error = error or body.get("error") or {}
        message = error.get("message") or error.get("code") if isinstance(error, dict) else str(error)
        late = isinstance(error, dict) and "expired" in str(error.get("code"))
        again = late or status in (408, 409, 429) or status >= 500
        return Line(None, message or "no answer", 0 if status == 200 else status, again)

    async def forget(self, id: str, handle: str) -> None:
        for file in [handle, *(await self.state(id)).files]:
            await self.model.send("DELETE", self._at(f"files/{file}"))


class GeminiPlace(OpenAIPlace):
    """The batches are those of OpenAI, but files have to go another way."""

    async def begin(self, label: str, handle: str, lines: list[str]) -> str:
        try:
            return await super().begin(label, handle, lines)
        except ModelError as error:
            if error.status == 400 and "recondition" in str(error):  # all that Google says about it
                error.args = (f"{error} Google does not allow batches for this key. That is so for keys without billing, "
                              "also if the price list says otherwise. Without batch=True, it works.",)  # fmt: skip
            raise

    def _google(self, rest: str) -> str:
        return self.model.base_url.replace("/v1beta/openai", rest)

    def _with_key(self) -> dict[str, str]:
        return {"x-goog-api-key": self.model.key(), "Authorization": ""}

    async def bring(self, label: str, lines: list[str]) -> str:
        content = "\n".join(lines).encode()
        headers = self._with_key() | {
            "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(content)),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
        }  # fmt: skip
        about = {"file": {"display_name": label}}
        begun = await self.model.send("POST", self._google("/upload/v1beta/files"), headers, json=about)
        headers = self._with_key() | {"X-Goog-Upload-Offset": "0", "X-Goog-Upload-Command": "upload, finalize"}
        done = await self.model.send("POST", begun.headers["x-goog-upload-url"], headers, content=content)
        return str(done.json()["file"]["name"])

    async def _file(self, file: str) -> str:
        address = self._google(f"/download/v1beta/{file}:download?alt=media")
        return (await self.model.send("GET", address, self._with_key())).content.decode()

    async def forget(self, id: str, handle: str) -> None:
        # The file with the answers belongs to the batch, and goes with it.
        await self.model.send("DELETE", self._google(f"/v1beta/{handle}"), self._with_key())
        await self.model.send("DELETE", self._google(f"/v1beta/{id}"), self._with_key())


class MistralPlace(OpenAIPlace):
    """Files like OpenAI, and batches with names of their own."""

    def line(self, id: str, body: dict[str, Any]) -> dict[str, Any]:
        return {"custom_id": id, "body": {k: v for k, v in body.items() if k != "model"}}

    async def begin(self, label: str, handle: str, lines: list[str]) -> str:
        body = {"input_files": [handle], "endpoint": self.path, "model": self.model.model, "timeout_hours": 24}
        return str((await self.model.send("POST", self._at("batch/jobs"), json=body)).json()["id"])

    async def find(self, handle: str, count: int, since: float) -> list[str]:
        page = (await self.model.send("GET", self._at("batch/jobs?page_size=100"))).json()
        return [str(b["id"]) for b in page.get("data") or () if handle in (b.get("input_files") or ())]

    async def state(self, id: str) -> State:
        batch = (await self.model.send("GET", self._at(f"batch/jobs/{id}"))).json()
        files = [f for f in (batch.get("output_file"), batch.get("error_file")) if f]
        over = batch["status"] in ("SUCCESS", "FAILED", "TIMEOUT_EXCEEDED", "CANCELLED")
        why = ""
        if batch["status"] == "FAILED" and not files:
            why = "; ".join(str(e.get("message")) for e in (batch.get("errors") or [])[:3]) or "unknown error"
        return State(over, why, files=files)


def refused(line: Line, name: str) -> ModelError:
    """The error of one question, as if it had been asked alone."""
    return ModelError(f"{name}: {line.error}", retry=line.retry, status=line.status)
