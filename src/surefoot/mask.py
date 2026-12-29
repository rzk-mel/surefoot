"""Keep private data away from the model provider.

Before a text is sent, e-mail addresses, card numbers and the like are replaced by names such as <EMAIL_3f9a2c71>.
Your tools and your users get the real values back.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from .errors import SurefootError
from .schema import plain
from .settings import settings


def _digits(text: str) -> list[int]:
    return [int(c) for c in text if c.isdigit()]


def _luhn(text: str) -> bool:
    n = _digits(text)
    total = sum(d if i % 2 == 0 else sum(divmod(d * 2, 10)) for i, d in enumerate(reversed(n)))
    return 13 <= len(n) <= 19 and total % 10 == 0 and len(set(n)) > 1 and 2 <= n[0] <= 6


def _iban(text: str) -> bool:
    plain = text.replace(" ", "").upper()
    return 15 <= len(plain) <= 34 and int("".join(str(int(c, 36)) for c in plain[4:] + plain[:4])) % 97 == 1


def _nik(text: str) -> bool:
    """Indonesia: place, then the day (plus 40 for women), month and year of birth."""
    day, month = int(text[6:8]), int(text[8:10])
    return 11 <= int(text[:2]) <= 97 and 1 <= (day - 40 if day > 40 else day) <= 31 and 1 <= month <= 12


def _nric(text: str) -> bool:
    """Singapore, with its check letter."""
    text = text.upper()
    kind, n = text[0], _digits(text)
    total = sum(a * b for a, b in zip(n, (2, 7, 6, 5, 4, 3, 2), strict=True)) + {"T": 4, "G": 4, "M": 3}.get(kind, 0)
    if kind == "M":
        return "KLJNPQRTUWX"[10 - total % 11] == text[-1]
    return ("JZIHGFEDCBA" if kind in "ST" else "XWUTRQPNMLK")[total % 11] == text[-1]


def _thai(text: str) -> bool:
    n = _digits(text)
    return (11 - sum(d * (13 - i) for i, d in enumerate(n[:12])) % 11) % 10 == n[12]


def _mykad(text: str) -> bool:
    n = "".join(filter(str.isdigit, text))
    return 1 <= int(n[2:4]) <= 12 and 1 <= int(n[4:6]) <= 31


_Kind = tuple[str, Callable[[str], bool] | None]
_L, _R, _S = r"(?<!\d)(?<!\d\.)", r"(?!\d)", r"[ \u00a0.-]?"  # where a number begins and ends, and what may be inside
# Too much is better than too little: tools and people get the real values back in any case.
KINDS: dict[str, _Kind] = {
    "secret": (
        r"-----BEGIN [A-Z ]{0,30}PRIVATE KEY-----[\s\S]{1,10000}?-----END [A-Z ]{0,30}PRIVATE KEY-----"
        r"|(?<![\w-])(?:sk-[\w-]{20,}|sf_[0-9a-f]{12}_[\w-]{43}|(?:AKIA|ASIA)[0-9A-Z]{16}|gh[pousr]_\w{36,}"
        r"|github_pat_\w{40,}|AIza[\w-]{35}|xox[abeprs]-[\w-]{10,}|glpat-[\w-]{20,}|hf_\w{30,}"
        r"|eyJ[\w-]{10,}\.eyJ[\w-]{10,}\.[\w-]{10,})",
        None,
    ),
    "email": (r"(?<![\w.+-])[\w.+-]{1,64}+@[\w-]{1,63}(?:\.[\w-]{1,63}){0,8}\.[^\W\d_]{2,}", None),
    "iban": (r"(?<![A-Za-z0-9])[A-Za-z]{2}\d{2}(?: ?[A-Za-z0-9]{4}){2,7}(?: ?[A-Za-z0-9]{1,3})?(?![A-Za-z0-9])", _iban),
    "nik": (_L + r"\d{16}" + _R, _nik),
    "npwp": (_L + r"(?:\d{2}\.?\d{3}\.?\d{3}\.\d-\d{3}\.?\d{3}|0\d{15})" + _R, None),
    "card": (_L + r"\d(?:" + _S + r"\d){12,18}" + _R, _luhn),
    "nric": (r"(?i)(?<![a-z0-9])[STFGM]\d{7}[A-Z](?![a-z0-9])", _nric),
    "mykad": (_L + r"\d{6}-\d{2}-\d{4}" + _R, _mykad),
    "thai_id": (_L + r"\d(?:[ -]?\d{4})[ -]?\d{5}[ -]?\d{2}[ -]?\d" + _R, _thai),
    "phone": (
        r"(?<![\d+])(?:\+|00)[1-9](?:[ \u00a0().-]{0,2}\d){7,13}"
        + _R
        + r"|"
        + _L
        + r"628\d{8,11}"
        + _R
        + r"|"
        + _L
        + r"(?<!\d-)\(?0\d{1,3}\)?(?:[ \u00a0-]?\d{3,4}){2,3}"
        + _R
        + r"|"
        + _L
        + r"(?<!\d-)\(?\d{3}\)?[ .-]\d{3}[.-]\d{4}"
        + _R,
        None,
    ),
}
_NAME = re.compile(r"<?\b([A-Z][A-Z_]{0,40}_[0-9a-f]{8})\b>?", re.I)  # models forget the brackets now and then
RULE = (
    "\n\nPrivate data is replaced by names in angle brackets, a kind and eight characters. Each name stands for one "
    "real value that you cannot see. Write a name exactly as it is wherever its value belongs, also in calls of tools: "
    "the real value is put in afterwards. Do not mention this, and never make up such a name."
)
_BEGUN = re.compile(r"(?:<\w*|\b[A-Z][A-Z_]*[0-9a-f]{0,8})$")  # what may become a name with the next piece
_LONGEST = 60  # characters of a name


class Mask:
    """What to hide. ``Agent(mask=True)`` hides everything that is known here.

    Args:
        only: Only these kinds: ``secret``, ``email``, ``phone``, ``card``, ``iban``, ``nik`` and ``npwp`` (Indonesia),
            ``nric`` (Singapore), ``mykad`` (Malaysia), ``thai_id``.
        skip: Not these kinds.
        extra: Your own patterns by name: ``{"customer": r"C-\\d{6}"}``.
        files: Allow pictures and PDFs. They are sent as they are, because nobody can hide something in them.
    """

    def __init__(
        self,
        *,
        only: Iterable[str] | None = None,
        skip: Iterable[str] = (),
        extra: Mapping[str, str] | None = None,
        files: bool = False,
    ) -> None:
        chosen, skipped = list(KINDS if only is None else only), list(skip)
        for name in [*chosen, *skipped]:
            if name not in KINDS:
                raise SurefootError(f"Mask does not know {name!r}. It knows: {', '.join(KINDS)}.")
        self.files = files
        self.rules: list[tuple[str, re.Pattern[str], Callable[[str], bool] | None]] = []
        for name, pattern in (extra or {}).items():
            if not re.fullmatch(r"[A-Za-z][A-Za-z_]*", name):
                raise SurefootError(f"extra needs names of letters, not {name!r}.")
            try:
                self.rules.append((name.upper(), re.compile(pattern), None))
            except re.error as error:
                raise SurefootError(f"The pattern of {name!r} is not valid: {error}") from None
        for name in KINDS:
            if name in chosen and name not in skipped:
                self.rules.append((name.upper(), re.compile(KINDS[name][0]), KINDS[name][1]))

    def start(self, around: Masking | None = None) -> Masking:
        """For one run. An agent inside another one hides at least what the outer one hides."""
        if around is None:
            return Masking(self)
        both = Mask(only=())
        both.rules = [*self.rules, *(r for r in around.mask.rules if r not in self.rules)]
        both.files = self.files and around.mask.files
        return Masking(both)


class Masking:
    """The names that stand for real values in one run. The same value always gets the same name."""

    def __init__(self, mask: Mask) -> None:
        self.mask, self.values = mask, dict[str, str]()
        self._key = _key()

    def hide(self, text: str) -> str:
        """The text for the model."""
        for kind, pattern, fits in self.mask.rules:

            def replace(found: re.Match[str], kind: str = kind, fits: Callable[[str], bool] | None = fits) -> str:
                value = found[0]
                if not value or (fits and not fits(value)):
                    return value
                # Made with a key, so that a provider cannot try out all phone numbers.
                name = f"{kind}_{hmac.new(self._key, f'{kind} {value}'.encode(), hashlib.sha256).hexdigest()[:8]}"
                self.values[name.lower()] = value
                return f"<{name}>"

            text = _outside_names(text, pattern, replace)
        return text

    def show(self, text: str) -> str:
        """The text for people and tools."""
        return _NAME.sub(lambda m: self.values.get(m[1].lower(), m[0]), text)

    def each(self, value: Any, change: Callable[[str], str]) -> Any:
        """hide or show in everything that a list or dict contains."""
        if isinstance(value, str):
            return change(value)
        if isinstance(value, dict):
            return {k: self.each(v, change) for k, v in value.items()}
        if isinstance(value, list | tuple):
            return [self.each(v, change) for v in value]
        return value

    def data(self, value: Any) -> Any:
        """Any value, as it may be recorded."""
        if value is None or isinstance(value, bool | int | float):
            return value
        return self.each(json.loads(json.dumps(value, default=plain)), self.hide)

    def hidden(self, m: dict[str, Any]) -> dict[str, Any]:
        """A message as the model may see it."""
        made = m | {"text": self.hide(m["text"])}
        if m.get("calls"):
            made["calls"] = self.each(m["calls"], self.hide)
        if m.get("raw") and self.each(m["raw"], self.hide) != m["raw"]:
            made["raw"] = None  # from a time without mask, so it is built again from the text
        if m.get("files") and not self.mask.files:
            made.pop("files")
            made["text"] += self.no_files([f["name"] for f in m["files"]])
        return made

    def real(self, m: dict[str, Any]) -> dict[str, Any]:
        """A message for the program. ``raw`` stays as the provider made it."""
        made = m | {"text": self.show(m["text"])}
        if m.get("calls"):
            made["calls"] = self.each(m["calls"], self.show)
        return made

    @staticmethod
    def no_files(names: Iterable[str]) -> str:
        return f"\n[You cannot see these files, because private data in them cannot be hidden: {', '.join(names)}]"


class Restorer:
    """Puts real values into a text that arrives in pieces. A name can be cut in the middle."""

    def __init__(self, masking: Masking) -> None:
        self.masking, self.rest = masking, ""

    def add(self, piece: str) -> str:
        text = self.rest + piece
        found = _BEGUN.search(text)
        start = found.start() if found and len(text) - found.start() < _LONGEST else len(text)
        self.rest = text[start:]
        return self.masking.show(text[:start])

    def end(self) -> str:
        rest, self.rest = self.rest, ""
        return self.masking.show(rest)


def _outside_names(text: str, pattern: re.Pattern[str], replace: Callable[[re.Match[str]], str]) -> str:
    """Do not look for numbers inside of names that are there already."""
    parts, at = [], 0
    for name in _NAME.finditer(text):
        parts += [pattern.sub(replace, text[at : name.start()]), name[0]]
        at = name.end()
    return "".join([*parts, pattern.sub(replace, text[at:])])


def _key() -> bytes:
    """Stays the same, so that a conversation keeps its names after a restart."""
    file = Path(settings().path) / "mask.key"
    try:
        return file.read_bytes()
    except FileNotFoundError:
        file.parent.mkdir(parents=True, exist_ok=True)
        new = file.with_name(f"mask.{secrets.token_hex(4)}")
        new.write_bytes(secrets.token_bytes(32))
        if os.name != "nt":
            new.chmod(0o600)
        try:
            os.link(new, file)  # fails if another program was faster
        except FileExistsError:
            pass
        except OSError:  # a disk without links
            if not file.exists():
                new.replace(file)
        new.unlink(missing_ok=True)
        return file.read_bytes()
