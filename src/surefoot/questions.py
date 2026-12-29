"""Questions that a tool from outside asks the user while it runs."""

from __future__ import annotations

import asyncio
import re
import sys
import webbrowser
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from .errors import BadValue
from .record import new_id

Answer = dict[str, Any] | bool | None


@dataclass(slots=True)
class Question:
    """What a server wants to know. Either ``fields`` to fill in, or a ``url`` to open."""

    source: str  # the server that asks
    text: str
    fields: dict[str, dict[str, Any]] = field(default_factory=dict)  # name to JSON Schema
    required: list[str] = field(default_factory=list)
    url: str = ""
    run: str = ""
    id: str = field(default_factory=new_id)

    @property
    def host(self) -> str:
        return urlsplit(self.url).hostname or ""


def question_from(source: str, params: dict[str, Any], run: str) -> Question:
    text = str(params.get("message", ""))
    if params.get("mode") == "url":
        url = str(params.get("url", ""))
        if urlsplit(url).scheme not in ("https", "http") or not urlsplit(url).hostname:
            raise BadValue(f"{source} wants to open {url!r}, which is not a web address")
        return Question(source, text, url=url, run=run)
    schema = params.get("requestedSchema") or {}
    fields = {str(k): v for k, v in (schema.get("properties") or {}).items() if isinstance(v, dict)}
    return Question(source, text, fields, [r for r in schema.get("required") or () if r in fields], run=run)


def choices(schema: dict[str, Any]) -> dict[Any, str]:
    """Allowed values and what to call them. Empty if anything goes."""
    inner = schema.get("items") or {} if schema.get("type") == "array" else schema
    titled = inner.get("oneOf") or inner.get("anyOf") or ()
    if titled:
        return {c.get("const"): str(c.get("title", c.get("const"))) for c in titled}
    names = inner.get("enumNames") or ()
    return {v: str(names[i] if i < len(names) else v) for i, v in enumerate(inner.get("enum") or ())}


def check(question: Question, given: dict[str, Any]) -> dict[str, Any]:
    """Turn what a person entered into what the server asked for. Raises BadValue."""
    made = {}
    for name, schema in question.fields.items():
        value = given.get(name)
        if value is None or value == "" or value == []:
            if name in question.required:
                raise BadValue(f"{name} is needed")
            continue
        made[name] = _value(name, schema, value)
    return made


def _value(name: str, schema: dict[str, Any], value: Any) -> Any:
    kind, allowed = schema.get("type"), choices(schema)
    if kind == "array":
        items = value if isinstance(value, list) else [v.strip() for v in str(value).split(",")]
        if wrong := [v for v in items if allowed and v not in allowed]:
            raise BadValue(f"{name}: {wrong[0]!r} is not one of {', '.join(map(str, allowed))}")
        if not schema.get("minItems", 0) <= len(items) <= schema.get("maxItems", len(items)):
            raise BadValue(f"{name}: wrong number of choices")
        return items
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if str(value).lower() in ("y", "yes", "true", "n", "no", "false"):
            return str(value).lower() in ("y", "yes", "true")
        raise BadValue(f"{name}: answer yes or no")
    if kind in ("integer", "number"):
        try:
            number = int(str(value)) if kind == "integer" else float(value)
        except ValueError:
            raise BadValue(f"{name}: {value!r} is not a number") from None
        if not schema.get("minimum", number) <= number <= schema.get("maximum", number):
            raise BadValue(f"{name}: {value} is out of range")
        return number
    text = str(value)
    if allowed and text not in allowed:
        raise BadValue(f"{name}: {text!r} is not one of {', '.join(map(str, allowed))}")
    if not schema.get("minLength", 0) <= len(text) <= schema.get("maxLength", len(text)):
        raise BadValue(f"{name}: wrong length")
    if schema.get("format") == "email" and not re.fullmatch(r"[^@\s]+@[^@\s]+", text):
        raise BadValue(f"{name}: {text!r} is not an email address")
    return text


_terminal = asyncio.Lock()


async def ask_in_terminal(question: Question) -> Answer:
    """None if nobody is there."""
    if not (sys.stdin and sys.stdin.isatty()):
        return None
    async with _terminal:
        return await asyncio.to_thread(_form, question)


def _form(q: Question) -> Answer:
    print(f"\n{q.source} asks: {q.text}")
    if q.url:
        print(f"  It wants to open a page at {q.host}:\n  {q.url}")
        if input("  Open it? [y]es, [n]o: ").strip().lower() not in ("y", "yes"):
            return False
        webbrowser.open(q.url)
        input("  Press Enter when you are done there. ")
        return {}
    if input("  Answer? Do not give passwords or keys here. [y]es, [n]o: ").strip().lower() not in ("y", "yes"):
        return False
    given: dict[str, Any] = {}
    for name, schema in q.fields.items():
        about = schema.get("title") or schema.get("description") or name
        options = f" ({', '.join(map(str, choices(schema)))})" if choices(schema) else ""
        usual = schema.get("default")
        hint = f" [{usual}]" if usual is not None else "" if name in q.required else " [skip]"
        while True:
            entered = input(f"  {about}{options}{hint}: ").strip()
            value = entered or usual
            try:
                given |= check(Question("", "", {name: schema}, [r for r in q.required if r == name]), {name: value})
                break
            except BadValue as error:
                print(f"  {error}")
    return given


# Who answers. The dev server puts itself here.
answerer: Callable[[Question], Awaitable[Answer]] = ask_in_terminal
