"""JSON Schema from Python types, and values back into those types.

Covers what tools and structured answers need. Pydantic models work too, but
pydantic is not required.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import enum
import inspect
import json
import re
import types
from collections.abc import Callable
from decimal import Decimal
from typing import (
    Annotated,
    Any,
    Literal,
    NotRequired,
    Required,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    is_typeddict,
)

from .errors import BadValue, SurefootError

Schema = dict[str, Any]
_PLAIN: dict[Any, Schema] = {
    str: {"type": "string"},
    int: {"type": "integer"},
    float: {"type": "number"},
    bool: {"type": "boolean"},
    Decimal: {"type": "string", "description": "A decimal number"},
    dt.datetime: {"type": "string", "format": "date-time"},
    dt.date: {"type": "string", "format": "date"},
    dt.time: {"type": "string", "format": "time"},
    type(None): {"type": "null"},
}


def _pydantic(kind: Any) -> bool:
    return isinstance(kind, type) and hasattr(kind, "model_json_schema") and hasattr(kind, "model_validate")


def _fields(kind: Any) -> dict[str, tuple[Any, bool]]:
    """Name to (type, required) for a dataclass or TypedDict."""
    hints = get_type_hints(kind, include_extras=True)
    if dataclasses.is_dataclass(kind):
        none = dataclasses.MISSING
        return {
            f.name: (hints[f.name], f.default is none and f.default_factory is none)
            for f in dataclasses.fields(kind)
            if f.init
        }
    bare = {n: get_args(h)[0] if get_origin(h) in (Required, NotRequired) else h for n, h in hints.items()}
    return {name: (hint, name in kind.__required_keys__) for name, hint in bare.items()}


def _object(fields: dict[str, tuple[Any, bool]]) -> Schema:
    return {
        "type": "object",
        "properties": {name: schema_of(kind) for name, (kind, _) in fields.items()},
        "required": [name for name, (_, needed) in fields.items() if needed],
        "additionalProperties": False,
    }


def schema_of(kind: Any) -> Schema:
    """The JSON Schema of a type."""
    if kind is Any or kind is inspect.Parameter.empty:
        return {}
    if kind in _PLAIN:
        return dict(_PLAIN[kind])
    origin, args = get_origin(kind), get_args(kind)
    if origin is Annotated:
        notes = [a for a in args[1:] if isinstance(a, str)]
        return schema_of(args[0]) | ({"description": " ".join(notes)} if notes else {})
    if origin is Literal:
        types_ = {type(a) for a in args}
        return {"enum": list(args)} | (schema_of(types_.pop()) if len(types_) == 1 else {})
    if origin in (Union, types.UnionType):
        return {"anyOf": [schema_of(a) for a in args]}
    if kind in (list, set, tuple) or origin in (list, set, frozenset) or (origin is tuple and args[1:] == (...,)):
        return {"type": "array"} | ({"items": schema_of(args[0])} if args else {})
    if kind is dict or origin is dict:
        return {"type": "object"} | ({"additionalProperties": schema_of(args[1])} if args else {})
    if isinstance(kind, type) and issubclass(kind, enum.Enum):
        return {"enum": [m.value for m in kind]}
    if dataclasses.is_dataclass(kind) or is_typeddict(kind):
        doc = _own_doc(kind)
        return _object(_fields(kind)) | ({"description": doc} if doc else {})
    if _pydantic(kind):
        return _inline(kind.model_json_schema())
    raise SurefootError(
        f"surefoot cannot describe the type {kind!r} to a model. "
        "Use str, int, float, bool, date, list, dict, Literal, Enum, a dataclass, a TypedDict or a pydantic model."
    )


def _own_doc(kind: Any) -> str:
    doc = inspect.cleandoc(kind.__doc__ or "")
    return "" if doc.startswith(f"{kind.__name__}(") else doc  # the text that dataclass generates


def _inline(schema: Schema) -> Schema:
    """Replace $ref by its target, because the schema becomes part of a larger one."""
    definitions = schema.get("$defs", {})

    def walk(node: Any, path: tuple[str, ...]) -> Any:
        if isinstance(node, list):
            return [walk(n, path) for n in node]
        if not isinstance(node, dict):
            return node
        if ref := node.get("$ref"):
            name = ref.rsplit("/", 1)[-1]
            if name in path:
                raise SurefootError(f"{name} contains itself. Models cannot fill recursive types.")
            return walk(definitions[name], (*path, name)) | {k: v for k, v in node.items() if k != "$ref"}
        return {k: walk(v, path) for k, v in node.items() if k != "$defs"}

    result: Schema = walk(schema, ())
    return result


def strict(schema: Any) -> Any:
    """The form that providers accept for guaranteed answers: every key required and nothing extra."""
    if isinstance(schema, list):
        return [strict(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "properties":
            out[key] = {name: strict(s) for name, s in value.items()}
        elif key not in ("default", "title"):
            out[key] = strict(value)
    if "properties" in out:
        out |= {"required": list(out["properties"]), "additionalProperties": False}
    return out


def convert(value: Any, kind: Any, where: str = "value") -> Any:
    """Turn decoded JSON into ``kind``. Raises BadValue with the exact place."""
    if kind is Any or kind is inspect.Parameter.empty:
        return value
    origin, args = get_origin(kind), get_args(kind)
    if origin is Annotated:
        return convert(value, args[0], where)
    if kind is type(None):
        if value is None:
            return None
    elif kind is bool:
        if isinstance(value, bool):
            return value
        if value in ("true", "false"):
            return value == "true"
    elif kind is str:
        if isinstance(value, str):
            return value
        if isinstance(value, int | float) and not isinstance(value, bool):
            return str(value)
    elif kind in (int, float, Decimal):
        return _number(value, kind, where)
    elif kind in (dt.datetime, dt.date, dt.time):
        try:
            return kind.fromisoformat(value)
        except (TypeError, ValueError):
            pass
    elif origin is Literal:
        if value in args:
            return value
    elif origin in (Union, types.UnionType):
        return _union(value, args, where)
    elif isinstance(kind, type) and issubclass(kind, enum.Enum):
        try:
            return kind(value)
        except ValueError:
            pass
    elif kind in (list, set, tuple) or origin in (list, set, frozenset, tuple):
        if isinstance(value, list):
            inner = args[0] if args else Any
            made = [convert(v, inner, f"{where}[{i}]") for i, v in enumerate(value)]
            return made if (origin or kind) is list else (origin or kind)(made)
    elif kind is dict or origin is dict:
        if isinstance(value, dict):
            return {k: convert(v, args[1] if args else Any, f"{where}.{k}") for k, v in value.items()}
    elif _pydantic(kind):
        try:
            return kind.model_validate(value)
        except ValueError as error:
            raise BadValue(f"{where}: {error}") from None
    elif isinstance(value, dict):
        filled = fill(value, _fields(kind), where)
        return filled if is_typeddict(kind) else kind(**filled)
    elif isinstance(kind, type) and isinstance(value, kind) and not isinstance(value, str | int | float | list | None):
        return value  # bytes and files from the journal; JSON has no such values
    raise BadValue(f"{where}: expected {_plain_name(kind)}, got {json.dumps(value, default=str)[:80]}")


def _number(value: Any, kind: Any, where: str) -> Any:
    if not isinstance(value, bool):
        try:
            made = kind(str(value) if kind is Decimal else value)
            if kind is not int or not isinstance(value, float) or value == made:
                return made
        except (TypeError, ValueError, ArithmeticError):
            pass
    raise BadValue(f"{where}: expected {kind.__name__}, got {json.dumps(value, default=str)[:80]}")


def _union(value: Any, args: tuple[Any, ...], where: str) -> Any:
    if value is None and type(None) in args:
        return None
    exact = [a for a in args if isinstance(a, type) and type(value) is a]
    problems = []
    for option in [*exact, *(a for a in args if a not in exact)]:
        try:
            return convert(value, option, where)
        except BadValue as error:
            problems.append(str(error))
    raise BadValue(problems[0] if len(args) == 2 and type(None) in args else f"{where}: fits none of the allowed types")


def _plain_name(kind: Any) -> str:
    if get_origin(kind) is Literal:
        return "one of " + ", ".join(repr(a) for a in get_args(kind))
    if isinstance(kind, type) and issubclass(kind, enum.Enum):
        return "one of " + ", ".join(repr(m.value) for m in kind)
    return getattr(kind, "__name__", str(kind))


def fill(value: dict[str, Any], fields: dict[str, tuple[Any, bool]], where: str = "") -> dict[str, Any]:
    """Convert named values, and complain about missing and unknown names."""
    prefix = f"{where}." if where else ""
    if unknown := [k for k in value if k not in fields]:
        raise BadValue(f"unknown field {prefix}{unknown[0]}; allowed: {', '.join(fields) or 'none'}")
    if missing := [k for k, (_, needed) in fields.items() if needed and k not in value]:
        raise BadValue(f"missing field {prefix}{missing[0]}")
    return {k: convert(v, fields[k][0], f"{prefix}{k}") for k, v in value.items()}


def parameters(function: Callable[..., Any]) -> tuple[dict[str, tuple[Any, bool]], Schema]:
    """Fields and schema of a function's parameters, with descriptions from the docstring."""
    try:
        hints = get_type_hints(function, include_extras=True)
    except NameError as error:
        raise SurefootError(f"{function.__name__}: a type hint cannot be resolved ({error}).") from None
    fields = {}
    for name, p in inspect.signature(function).parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD, p.POSITIONAL_ONLY):
            raise SurefootError(
                f"{function.__name__}: a tool cannot have *args, **kwargs or positional-only parameters."
            )
        if name not in hints:
            raise SurefootError(f"{function.__name__}: give {name!r} a type hint, for example `{name}: str`.")
        fields[name] = (hints[name], p.default is p.empty)
    schema = _object(fields)
    for name, text in _argument_notes(inspect.getdoc(function) or "").items():
        if name in schema["properties"]:
            schema["properties"][name].setdefault("description", text)
    return fields, schema


def _argument_notes(doc: str) -> dict[str, str]:
    """Descriptions from an "Args:" section."""
    match = re.search(r"^Args:\n((?:[ \t]+.*\n?|\n)+)", doc, re.M)
    if not match:
        return {}
    notes = re.findall(r"^\s+(\w+)(?: \([^)]*\))?:\s*(.+(?:\n\s{6,}.+)*)", match[1], re.M)
    return {name: " ".join(text.split()) for name, text in notes}


def to_text(value: Any) -> str:
    """What a model gets to read for a tool result."""
    if hasattr(value, "for_model"):
        return str(value.for_model())
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=plain)


def plain(value: Any) -> Any:
    """Fallback for json.dumps."""
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, set | frozenset):
        return sorted(value, key=str)
    return str(value)
