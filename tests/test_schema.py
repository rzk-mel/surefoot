import dataclasses
import datetime as dt
import enum
from decimal import Decimal
from typing import Annotated, Any, Literal, NotRequired, TypedDict

import pytest
from pydantic import BaseModel

from surefoot import SurefootError, tool
from surefoot.errors import BadValue
from surefoot.schema import convert, schema_of, strict, to_text


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


@dataclasses.dataclass
class Address:
    """Where someone lives."""

    street: str
    number: int = 1


class Person(TypedDict):
    name: str
    age: NotRequired[int]


class Inner(BaseModel):
    x: int


class Outer(BaseModel):
    inner: Inner
    many: list[Inner] = []


@pytest.mark.parametrize(
    ("kind", "given", "expected"),
    [
        (int, 3, 3), (int, "3", 3), (int, 3.0, 3), (float, 2, 2.0), (str, 5, "5"), (bool, "true", True),
        (Decimal, 1.1, Decimal("1.1")), (dt.date, "2026-01-05", dt.date(2026, 1, 5)), (None | int, None, None),
        (int | str, "7", "7"), (Literal["a", "b"], "a", "a"), (Color, "red", Color.RED), (list[int], ["1", 2], [1, 2]),
        (set[str], ["a", "a"], {"a"}), (tuple[int, ...], [1, 2], (1, 2)), (dict[str, float], {"a": 1}, {"a": 1.0}),
        (Address, {"street": "x"}, Address("x", 1)), (Person, {"name": "n"}, {"name": "n"}),
        (Annotated[int, "how many"], 4, 4), (Any, [1], [1]), (dict, {"a": 1}, {"a": 1}), (type(None), None, None),
        (list[Address], [{"street": "x", "number": 2}], [Address("x", 2)]),
    ],
)  # fmt: skip
def test_values_become_their_type(kind, given, expected):
    made = convert(given, kind)
    assert made == expected
    assert type(made) is type(expected)
    schema_of(kind)


@pytest.mark.parametrize(
    ("kind", "given", "message"),
    [
        (int, "x", "expected int"), (int, 3.5, "expected int"), (int, True, "expected int"), (bool, 1, "expected bool"),
        (dt.date, "05/01/2026", "expected date"), (Literal["a"], "z", "one of 'a'"), (Color, "green", "'red', 'blue'"),
        (list[int], [1, "x"], r"value\[1\]"), (Address, {}, "missing field value.street"),
        (Address, {"street": "x", "zip": 1}, "unknown field value.zip"), (int | bool, "x", "none of the allowed"),
        (int | None, "x", "expected int"), (Outer, {}, "inner"), (str, None, "expected str"),
        (str, ["a"], "expected str"),
    ],
)  # fmt: skip
def test_wrong_values_say_where(kind, given, message):
    with pytest.raises(BadValue, match=message):
        convert(given, kind)


def test_pydantic_models_are_flat_and_strict():
    schema = schema_of(Outer)
    assert "$ref" not in str(schema)
    assert convert({"inner": {"x": 1}}, Outer) == Outer(inner=Inner(x=1))
    tight = strict(schema)
    assert tight["required"] == ["inner", "many"]
    assert tight["properties"]["inner"]["additionalProperties"] is False
    assert "title" not in str(tight)


class Node(BaseModel):
    child: "Node | None" = None


def test_types_that_a_model_cannot_fill():
    with pytest.raises(SurefootError, match="contains itself"):
        schema_of(Node)
    with pytest.raises(SurefootError, match="cannot describe"):
        schema_of(object)


def test_a_tool_is_described_by_its_signature():
    @tool
    def book(city: str, nights: Annotated[int, "how long"] = 1, tags: list[str] | None = None) -> str:
        """Book a hotel.

        Args:
            city: Where to stay,
                in English.
            tags (list): Extra wishes.
        """
        return f"{city} {nights}"

    assert book.description == "Book a hotel."
    p = book.schema["properties"]
    assert p["city"]["description"] == "Where to stay, in English."
    assert p["nights"]["description"] == "how long"
    assert p["tags"]["description"] == "Extra wishes."
    assert book.schema["required"] == ["city"]
    assert book("Solo", nights=2) == "Solo 2"  # still a normal function


def test_functions_that_cannot_be_tools():
    with pytest.raises(SurefootError, match="type hint"):
        tool(lambda x: x)
    with pytest.raises(SurefootError, match=r"\*args"):

        @tool
        def many(*args: int) -> None: ...

    with pytest.raises(SurefootError, match="effect"):
        tool(effect="maybe")(len)


def test_results_become_text():
    value = {"a": Address("x"), "c": Color.RED, "d": dt.date(2026, 1, 5), "s": {2, 1}, "p": Inner(x=1), "o": 1 + 2j}
    assert to_text(value) == (
        '{"a": {"street": "x", "number": 1}, "c": "red", "d": "2026-01-05", "s": [1, 2], "p": {"x": 1}, "o": "(1+2j)"}'
    )
    assert to_text("hé") == "hé"
