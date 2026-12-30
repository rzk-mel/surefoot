"""Keep private data away from the model provider.

Before a text is sent, e-mail addresses, card numbers and the like are replaced by names such as <EMAIL_3f9a2c71>.
Your tools and your users get the real values back.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import inspect
import json
import os
import re
import secrets
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

from .database import changing
from .errors import SurefootError
from .files import unpack
from .reading import Names, finder, read_here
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
_Rule = tuple[str, re.Pattern[str] | Names, Callable[[str], bool] | None]
_NAME = re.compile(r"<?\b([A-Z][A-Z_]{0,40}_[0-9a-f]{8})\b>?", re.I)  # models forget the brackets now and then
RULE = (
    "\n\nPrivate data is replaced by names in angle brackets, a kind and eight characters. Each name stands for one "
    "real value that you cannot see. Write a name exactly as it is wherever its value belongs, also in calls of tools: "
    "the real value is put in afterwards. Do not mention this, and never make up such a name."
)
_BEGUN = re.compile(r"(?:<\w*|\b[A-Z][A-Z_]*[0-9a-f]{0,8})$")  # what may become a name with the next piece
_LONGEST = 60  # characters of a name


def _long_number(text: str) -> bool:
    digits = sum(c.isdigit() for c in text)
    amount = re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", text)  # 1.500.000.000
    return digits >= 8 and digits >= 0.7 * sum(c.isalnum() or c == "|" for c in text) and not amount


# A picture is read with mistakes: O for 0, l for 1. So there every long number and everything with an @ is hidden,
# also if its check digit is wrong.
_LOOKS = "0-9OoQDIl|SBZ"
_READ: list[_Rule] = [
    ("NUMBER", re.compile(rf"(?<!\w)[{_LOOKS}](?:[ .:-]?[{_LOOKS}]){{11,22}}(?!\w)"), _long_number),
    ("EMAIL", re.compile(r"[\w.+-]{2,64}+ ?@ ?[\w-]+(?:[. ][\w-]+){0,3}"), None),
]


class Mask:
    """What to hide. ``Agent(mask=True)`` hides everything that is known here.

    Args:
        only: Only these kinds: ``secret``, ``email``, ``phone``, ``card``, ``iban``, ``nik`` and ``npwp`` (Indonesia),
            ``nric`` (Singapore), ``mykad`` (Malaysia), ``thai_id``.
        skip: Not these kinds.
        extra: Your own patterns by name: ``{"customer": r"C-\\d{6}"}``.
        names: Names of people, streets, companies or anything else that you know: a list, or a function that returns
            one and is called for every run. Also found: small letters, the last name first, and one part of a name.
        find: Finds names and addresses that are on no list, on this computer: a function that gets a text and returns
            them, or ``"gliner/urchade/gliner_multi_pii-v1"``. It misses some.
        files: ``"text"`` reads pictures and PDFs on this computer and sends only their words, with the private ones
            hidden. ``True`` sends them as they are, and ``False`` refuses them.
    """

    def __init__(
        self,
        *,
        only: Iterable[str] | None = None,
        skip: Iterable[str] = (),
        extra: Mapping[str, str] | None = None,
        names: Iterable[str] | Callable[[], Iterable[str]] = (),
        find: str | Callable[[str], Any] | None = None,
        files: bool | Literal["text"] = "text",
    ) -> None:
        chosen, skipped = list(KINDS if only is None else only), list(skip)
        for name in [*chosen, *skipped]:
            if name not in KINDS:
                raise SurefootError(f"Mask does not know {name!r}. It knows: {', '.join(KINDS)}.")
        if files not in (True, False, "text"):
            raise SurefootError('files must be "text", True or False.')
        if isinstance(names, str):
            raise SurefootError("names must be a list, not one text.")
        self.files = files
        self.names = names if callable(names) else Names(names)
        self.finders = [finder(find)] if find else []
        self.rules: list[_Rule] = []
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
        made = Masking(self)
        made.rules += [r for r in around.rules if r not in made.rules]
        made.finders += [f for f in around.finders if f not in made.finders]
        made.files = min(made.files, around.files, key=(False, "text", True).index)
        return made


class Masking:
    """The names that stand for real values in one run. The same value always gets the same name."""

    def __init__(self, mask: Mask) -> None:
        self.values = dict[str, str]()
        self.learned = list[list[Any]]()  # what the finders have found
        self.files, self.finders, self._seen = mask.files, list(mask.finders), set[str]()
        self.found = {kind: Names(parts=kind == "NAME") for kind in ("NAME", "ADDRESS")}  # by the finders
        known = mask.names if isinstance(mask.names, Names) else Names(mask.names())
        # Patterns come first, because a name can be a part of an e-mail address.
        self.rules: list[_Rule] = [*mask.rules, ("NAME", known, None), *((k, n, None) for k, n in self.found.items())]
        self._key = _key()

    async def learn(self, value: Any) -> None:
        """Let the finders look at every text in it, before it is hidden."""
        if not self.finders:
            return
        texts: list[str] = []

        def collect(text: str) -> str:
            texts.append(text)
            return text

        self.each(value, collect)
        for text in texts:
            if text in self._seen or not re.search(r"[^\W\d_]{2}", text):
                continue
            for find in self.finders:
                got = await find(text) if inspect.iscoroutinefunction(find) else await asyncio.to_thread(find, text)
                for item in got or ():
                    kind, name = item if isinstance(item, tuple) else ("NAME", item)
                    if len(name.strip()) > 1 and not _NAME.search(name):
                        self.learned.append([kind, name])
                        self.found["ADDRESS" if kind == "ADDRESS" else "NAME"].add(name, small=name[0].islower())
            self._seen.add(text)

    def recall(self, values: dict[str, str], learned: list[list[Any]]) -> None:
        """Go on with the names of a run that was interrupted."""
        self.values |= values
        self.learned += [entry for entry in learned if entry not in self.learned]
        for kind, name in learned:
            self.found["ADDRESS" if kind == "ADDRESS" else "NAME"].add(name, small=name[0].islower())

    async def ready(self, m: dict[str, Any], strict: bool = True) -> dict[str, Any]:
        """A message as the model may see it. Files are read here, and names are looked for."""
        if m.get("files") and self.files == "text":
            made = {k: v for k, v in m.items() if k != "files"}
            for f in m["files"]:
                try:
                    pages = await asyncio.to_thread(read_here, unpack(f))
                except SurefootError:
                    if strict and not f.get("part"):
                        raise
                    made["text"] += self.no_files([f["name"]])
                    continue
                texts = [(place, self._loosely(text) if read else text) for place, text, read in pages]
                words = "\n\n".join("\n".join(p for p in page if p) for page in texts)
                about = "You get only the words in it, and cannot see it"
                made["text"] += f'\n<file name="{f["name"]}">\n[{about}]\n{words or "[no words]"}\n</file>'
            m = made
        await self.learn([m["text"], [c["args"] for c in m.get("calls") or ()]])
        return self.hidden(m)

    def _loosely(self, text: str) -> str:
        """For words that were read from a picture."""
        return self.hide(self.hide(text), _READ)

    def hide(self, text: str, rules: list[_Rule] | None = None) -> str:
        """The text for the model."""
        for kind, pattern, fits in self.rules if rules is None else rules:

            def replace(found: Any, kind: str = kind, fits: Callable[[str], bool] | None = fits) -> str:
                value: str = found[0]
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
        if m.get("files") and self.files is not True:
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


def _outside_names(text: str, pattern: re.Pattern[str] | Names, replace: Callable[[Any], str]) -> str:
    """Do not look for numbers inside of names that are there already."""
    parts, at = [], 0
    for name in _NAME.finditer(text):
        parts += [pattern.sub(replace, text[at : name.start()]), name[0]]
        at = name.end()
    return "".join([*parts, pattern.sub(replace, text[at:])])


def _key() -> bytes:
    """Stays the same, so that a conversation keeps its names after a restart."""
    if settings().database:  # all servers have to use the same
        with changing("mask.key") as now:
            now[0] = found = now[0] or secrets.token_hex(32)
            return bytes.fromhex(found)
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
