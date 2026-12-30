import io
import json
import random
import re
import sys
import time

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont

from surefoot import Agent, File, Flow, Mask, Memory, SurefootError, tool
from surefoot.mask import KINDS, Restorer
from surefoot.record import flush, get_run
from surefoot.testing import Scripted, call

MAIL, CARD, NIK = "budi@example.co.id", "4111 1111 1111 1111", "3201011503900001"


def hidden(text, **settings):
    return Mask(**settings).start().hide(text)


def sent(model):
    return json.dumps([[r.instructions, r.messages] for r in model.requests], ensure_ascii=False)


@pytest.mark.parametrize(
    ("kind", "text"),
    [
        ("email", MAIL),
        ("email", "a.b+c@sub.example.com"),
        ("card", CARD),
        ("card", "5555-5555-5555-4444"),
        ("card", "378282246310005"),
        ("iban", "DE89 3704 0044 0532 0130 00"),
        ("iban", "GB82WEST12345698765432"),
        ("nik", NIK),
        ("nik", "3201015503900001"),  # a woman
        ("npwp", "01.234.567.8-901.000"),
        ("npwp", "0012345678901000"),
        ("nric", "S1234567D"),
        ("nric", "M5043078W"),
        ("mykad", "900115-14-5678"),
        ("thai_id", "1-1017-00203-45-0"),
        ("phone", "+62 812-3456-7890"),
        ("phone", "081234567890"),
        ("phone", "0812-3456-7890"),
        ("phone", "6281234567890"),
        ("phone", "(021) 555 1234"),
        ("phone", "+1 (415) 555-0132"),
        ("phone", "+65 9123 4567"),
        ("secret", "sk-proj-abcdefghij1234567890"),
        ("secret", "AKIAIOSFODNN7EXAMPLE"),
        ("secret", "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----"),
    ],
)
def test_it_finds(kind, text):
    m = Mask().start()
    for around in ("{}", "It is {}.", "x:{},y", "({})", '{{"a": "{}"}}', "No.{}"):
        whole = around.format(text)
        found = m.hide(whole)
        assert text not in found
        assert f"<{kind.upper()}_" in found
        assert m.show(found) == whole
    assert m.hide(found) == found  # once is enough


@pytest.mark.parametrize(
    "text",
    ["Order 12345", "$1,234,567.89", "2026-12-30 10:15:00", "0.4539578112345678", "10.0.0.1", "4111 1111 1111 1112",
     "v1.2.3", "PO-2026-00123", "7f3c9a52-1b2d-4c3e-8f90-a1b2c3d4e5f6", "1767052800000", "Rp 1.500.000.000"],
)  # fmt: skip
def test_it_leaves_other_things_alone(text):
    assert hidden(text) == text


def test_settings():
    assert hidden(f"{MAIL} {CARD}", only=["card"]).startswith(MAIL)
    assert hidden(f"{MAIL} {CARD}", skip=["card"]).endswith(CARD)
    assert "C-123456" not in hidden("Customer C-123456", extra={"customer": r"C-\d{6}"})
    for wrong in ({"only": ["mail"]}, {"skip": ["x"]}, {"extra": {"a b": "x"}}, {"extra": {"a": "("}}):
        with pytest.raises(SurefootError):
            Mask(**wrong)


def test_the_model_never_sees_it_but_tools_and_people_do():
    got = []

    @tool(effect="read")
    def find(email: str) -> dict:
        """Find a customer."""
        got.append(email)
        return {"email": email, "phone": "+62 812-3456-7890", "nik": int(NIK)}

    def answer(request):
        return "Call " + json.loads(request.messages[-1]["text"].replace("<NIK", '"<NIK').replace(">}", '>"}'))["phone"]

    def ask(request):
        return call("find", email=request.messages[0]["text"].split()[-1])

    model = Scripted(ask, answer)
    result = Agent("You help. Write to help@example.com.", model=model, tools=[find], mask=True).run(f"Who is {MAIL}")
    assert got == [MAIL]
    assert result.text == result.output == "Call +62 812-3456-7890"
    assert result.messages[0]["text"] == f"Who is {MAIL}"
    assert result.messages[1]["calls"][0]["args"] == {"email": MAIL}
    everything = sent(model)
    for private in (MAIL, "812-3456", NIK, "help@example.com"):
        assert private not in everything
    flush()
    record = json.dumps(get_run(result.id)) + result.trace()
    for private in (MAIL, "812-3456", NIK, "help@example.com"):
        assert private not in record


def test_streams_put_names_together_again():
    m = Mask().start()
    name = m.hide(MAIL)
    for given in (name, name.strip("<>")):  # some models forget the brackets
        text = f"Write to {given}, 1 < 2, <b>now</b> A <"
        for size in range(1, 30):
            r = Restorer(m)
            pieces = [r.add(text[i : i + size]) for i in range(0, len(text), size)]
            assert "".join([*pieces, r.end()]) == f"Write to {MAIL}, 1 < 2, <b>now</b> A <"
    stream = Agent(model=Scripted(lambda r: r.messages[0]["text"] + " ok"), mask=True).stream(MAIL)
    assert "".join(e.text for e in stream if e.type == "text") == f"{MAIL} ok"


def test_a_conversation_keeps_its_names_and_loses_old_raw_data():
    model = Scripted("hi", "ho", "hu")
    agent = Agent(model=model)
    first = agent.run(MAIL)
    first.messages[1]["raw"] = [{"text": f"hello {MAIL}"}]
    masked = agent.copy(mask=True)
    second = masked.run("and?", history=first.messages)
    masked.run("and?", history=second.messages)
    a, b = model.requests[1].messages, model.requests[2].messages
    assert MAIL not in json.dumps([a, b])
    assert a[0] == b[0]
    assert a[1]["raw"] is None


def test_structured_answers_and_agents_inside():
    inner_model = Scripted(lambda r: r.messages[0]["text"])
    inner = Agent(model=inner_model, name="helper", description="Helps.")
    outer_model = Scripted(
        lambda r: call("helper", task=r.messages[0]["text"]), lambda r: {"value": [r.messages[-1]["text"]]}
    )
    result = Agent(model=outer_model, tools=[inner], output=list[str], mask=True).run(MAIL)
    assert result.output == [MAIL]
    assert MAIL not in sent(inner_model) + sent(outer_model)


def test_an_agent_inside_cannot_hide_less():
    inner_model = Scripted("ok")
    inner = Agent(model=inner_model, name="helper", description="Helps.", mask=Mask(only=["card"], files=True))
    Agent(model=Scripted(lambda r: call("helper", task=f"{MAIL} {CARD}"), "ok"), tools=[inner], mask=True).run("x")
    assert MAIL not in sent(inner_model)
    assert CARD not in sent(inner_model)


def test_memory_keeps_real_values_and_the_model_gets_names():
    model = Scripted(lambda r: call("remember", note=f"Mail: {r.messages[0]['text']}"), "ok", "hi")
    agent = Agent(model=model, memory=True, mask=True)
    agent.run(MAIL, user="budi")
    agent.run("hello", user="budi")
    assert Memory().notes("budi")[0].text == f"Mail: {MAIL}"
    assert "Mail: <EMAIL_" in model.requests[2].instructions
    assert MAIL not in sent(model)


def picture(*lines):
    image = Image.new("RGB", (900, 80 + 55 * len(lines)), "white")
    for n, line in enumerate(lines):
        ImageDraw.Draw(image).text((20, 20 + n * 55), line, fill="black", font=ImageFont.load_default(28))
    out = io.BytesIO()
    image.save(out, "PNG")
    return File(out.getvalue(), "card.png")


def test_files_can_be_refused_or_sent_as_they_are():
    agent = Agent(model=Scripted("ok"), mask=Mask(files=False))
    with pytest.raises(SurefootError, match="does not allow"):
        agent.run("look", files=[picture()])
    model = Scripted("ok")
    agent.copy(model=model, mask=Mask(files=True)).run("look", files=[picture()])
    assert model.requests[0].messages[0]["files"]
    with pytest.raises(SurefootError, match="files must be"):
        Mask(files="no")


def test_the_words_in_a_picture_are_read_here_and_hidden():
    pytest.importorskip("rapidocr")
    card = picture("Order 4711", f"NIK {NIK}", f"Mail {MAIL}")
    model = Scripted("ok", "ok")
    agent = Agent(model=model, mask=True)
    result = agent.run("What is this?", files=[card])
    agent.run("And?", history=result.messages)
    for request in model.requests:
        first = request.messages[0]
        assert "files" not in first
        assert "Order 4711" in first["text"]
        assert "<NIK_" in first["text"]
        assert "<EMAIL_" in first["text"]
    assert NIK not in sent(model)
    assert MAIL not in sent(model)

    @tool(effect="read")
    def scan() -> File:
        """Scan a card."""
        return card

    model = Scripted(call("scan"), "ok")
    result = Agent(model=model, tools=[scan], mask=True).run("scan")
    assert "Order 4711" in model.requests[1].messages[-1]["text"]
    assert NIK not in sent(model)
    assert result.files[0].data == card.data


@pytest.mark.parametrize(
    "text",
    ["32O1011503900001", "3201 0115 0390 0002", "4111-1111-1111-1112", "ani.wijaya@example com", "l2345678901234"],
)
def test_numbers_that_were_read_wrongly_are_hidden_too(text):
    m = Mask().start()
    assert text not in m._loosely(f"No {text} x")
    assert m.show(m._loosely(f"No {text} x")) == f"No {text} x"


def test_amounts_and_short_numbers_in_pictures_stay():
    m = Mask().start()
    for text in ("Total 1.500.000.000", "12 x 4.500", "30-12-2026", "Invoice 4711", "SOLD OUT IBIZA"):
        assert m._loosely(text) == text


def test_the_words_in_a_pdf_are_read_here_and_hidden():
    pages = [picture("Page with", "a scan 4711", f"Mail {MAIL}")]
    images = [Image.open(io.BytesIO(p.data)) for p in pages]
    out = io.BytesIO()
    images[0].save(out, "PDF")
    model = Scripted("ok")
    pytest.importorskip("rapidocr")
    Agent(model=model, mask=True).run("Read", files=[File(out.getvalue(), "scan.pdf")])
    said = model.requests[0].messages[0]["text"]
    assert "[page 1]" in said
    assert "4711" in said
    assert MAIL not in said


def test_without_the_reader_nothing_is_sent(monkeypatch):
    from surefoot import reading

    monkeypatch.setitem(sys.modules, "rapidocr", None)
    reading._reader.cache_clear()
    model = Scripted("never")
    with pytest.raises(SurefootError, match="pip install rapidocr"):
        Agent(model=model, mask=True).run("look", files=[picture("x")])
    assert model.requests == []

    @tool(effect="read")
    def scan() -> File:
        """Scan a card."""
        return picture("x")

    model = Scripted(call("scan"), "ok")
    Agent(model=model, tools=[scan], mask=True).run("look")
    assert "cannot see these files" in model.requests[1].messages[-1]["text"]
    assert "files" not in model.requests[1].messages[-1]


@pytest.mark.parametrize(
    ("text", "gone"),
    [
        ("Ani Wijaya called.", "Ani Wijaya"),
        ("ani wijaya called", "ani wijaya"),
        ("WIJAYA, ANI", "WIJAYA, ANI"),
        ("Bu Wijaya called.", "Wijaya"),
        ("Budi", "Budi"),
        ("It is Ani Wijaya's.", "Ani Wijaya"),
        ("ini Budi-nya", "Budi"),
        ("for Dewi Ayu Lestari.", "Dewi Ayu Lestari"),
        ("at Jl. Kebon Jeruk 12", "Jl. Kebon Jeruk 12"),
        ("It is O'Brien-Smith.", "O'Brien-Smith"),
    ],
)
def test_known_names(text, gone):
    names = ["Ani Wijaya", "Budi", "Dewi Ayu Lestari", "Jl. Kebon Jeruk 12", "O'Brien-Smith"]
    m = Mask(names=names).start()
    found = m.hide(text)
    assert gone not in found
    assert found.count("<NAME_") == 1
    assert m.show(found) == text


def test_names_leave_other_words_alone():
    m = Mask(names=["Bunga", "Ani Wijaya"]).start()
    for text in ("the bunga is 5%", "animal", "wijayakusuma"):
        assert m.hide(text) == text
    assert m.hide(f"{MAIL} ani.wijaya@x.com").count("<EMAIL_") == 2


def test_a_long_list_of_names_is_fast():
    names = [f"First{i} Last{i}" for i in range(100_000)]
    m = Mask(names=names).start()
    text = "Some words about First500 Last500 and nobody else. " * 500
    started = time.perf_counter()
    assert "Last500" not in m.hide(text)
    assert time.perf_counter() - started < 3


def test_names_from_a_function_are_asked_for_every_run():
    known = []
    model = Scripted("ok", "ok")
    agent = Agent(model=model, mask=Mask(names=lambda: known))
    agent.run("Ani Wijaya")
    known.append("Ani Wijaya")
    agent.run("Ani Wijaya")
    assert model.requests[0].messages[0]["text"] == "Ani Wijaya"
    assert "Wijaya" not in model.requests[1].messages[0]["text"]
    for wrong in ("Ani", [5]):
        with pytest.raises(SurefootError, match="names must be"):
            Mask(names=wrong)


def test_a_finder_sees_every_text_before_the_model():
    looked = []

    def find(text):
        looked.append(text)
        return [n for n in ("Siti Rahma",) if n in text] + [("ADDRESS", a) for a in ("Jl. Melati 5",) if a in text]

    @tool(effect="read")
    def customer(name: str) -> str:
        """Look up a customer."""
        assert name == "Siti Rahma"
        return "Siti Rahma lives at Jl. Melati 5"

    model = Scripted(lambda r: call("customer", name=r.messages[0]["text"]), lambda r: r.messages[-1]["text"], "ok")
    agent = Agent(model=model, tools=[customer], mask=Mask(find=find))
    result = agent.run("Siti Rahma")
    assert result.text == "Siti Rahma lives at Jl. Melati 5"
    assert "<ADDRESS_" in model.requests[1].messages[-1]["text"]
    agent.run("Go on", history=result.messages)
    assert "Siti" not in sent(model)
    assert "Melati" not in sent(model)

    async def later(text):
        return ["Siti Rahma"]

    model = Scripted("ok")
    agent.copy(model=model, mask=Mask(find=later)).run("Siti Rahma")
    assert "Siti" not in sent(model)


def test_a_finder_that_fails_ends_the_run():
    def find(text):
        raise RuntimeError("broken")

    model = Scripted("never")
    with pytest.raises(RuntimeError, match="broken"):
        Agent(model=model, mask=Mask(find=find)).run("x yz")
    assert model.requests == []
    with pytest.raises(SurefootError, match="find must be"):
        Mask(find="gpt-x")


def test_a_model_as_finder(monkeypatch):
    from types import SimpleNamespace

    from surefoot import reading

    class Fake:
        @staticmethod
        def from_pretrained(name):
            assert name == "some/model"
            return Fake()

        def predict_entities(self, text, labels, threshold):
            return [
                {"label": "person", "text": n, "start": text.index(n), "end": text.index(n) + len(n)}
                for n in ("Siti Rahma", "Joko")
                if n in text
            ]

    monkeypatch.setitem(sys.modules, "gliner", SimpleNamespace(GLiNER=Fake))
    reading._gliner.cache_clear()
    model = Scripted("ok")
    Agent(model=model, mask=Mask(find="gliner/some/model")).run("Siti Rahma " + "and more words " * 200 + "Joko")
    assert "Siti" not in sent(model)
    assert "Joko" not in sent(model)
    monkeypatch.setitem(sys.modules, "gliner", None)
    reading._gliner.cache_clear()
    with pytest.raises(SurefootError, match="pip install gliner"):
        Agent(model=Scripted("x"), mask=Mask(find="gliner/some/model")).run("Siti")


def test_questions_to_embedders_are_hidden(monkeypatch):
    import asyncio

    from surefoot import engine
    from surefoot.models import base
    from surefoot.rank import find_embedder

    seen = []

    def answer(request):
        seen.append(request.content.decode())
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}], "usage": {"total_tokens": 1}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(base, "_client", lambda: client)
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    embed = find_embedder("openai/text-embedding-3-small")
    run = engine.Run("agent", "", "", "", None)
    run.masking = Mask().start()

    async def go():
        engine.current.set(run)
        await embed([f"orders of {MAIL}"], question=True)

    asyncio.run(go())
    assert seen
    assert MAIL not in seen[0]


def test_a_cut_cannot_uncover_half_a_number(monkeypatch):
    from surefoot import engine

    monkeypatch.setattr(engine, "RESULT_LIMIT", 20)

    @tool(effect="read")
    def look() -> str:
        """Look."""
        return "x" * 10 + CARD

    model = Scripted(call("look"), "ok")
    Agent(model=model, tools=[look], mask=True).run("x")
    assert "4111" not in model.requests[1].messages[-1]["text"]


def test_a_flow_uses_the_masks_of_its_agents():
    model = Scripted("ok")
    flow = Flow("f")
    flow.step("a", Agent(model=model, name="a", mask=True))
    flow.run(MAIL)
    assert MAIL not in sent(model)


@pytest.mark.files_only
def test_names_depend_on_the_key_of_the_folder(tmp_path, monkeypatch):
    first = hidden(MAIL)
    assert hidden(MAIL) == first
    (tmp_path / ".surefoot" / "mask.key").unlink()
    assert hidden(MAIL) != first


def test_it_is_fast_also_with_strange_texts():
    m = Mask().start()
    random.seed(1)
    parts = [
        "a.",
        "eyJ-",
        "-",
        "@",
        "1 ",
        "0-",
        "+1",
        "sk-",
        "DE12",
        "a@a.",
        "-----BEGIN PRIVATE KEY-----",
        "<",
        "4111 ",
    ]
    for part in [*parts, "".join(random.choices("".join(parts), k=5000))]:
        text = (part * 60_000)[:60_000]
        started = time.perf_counter()
        m.hide(text)
        assert time.perf_counter() - started < 3, part
    assert set(KINDS) == {"secret", "email", "iban", "nik", "npwp", "card", "nric", "mykad", "thai_id", "phone"}


def test_questions_beside_the_conversation_are_hidden_too():
    import asyncio

    from surefoot import engine
    from surefoot.errors import ModelError
    from surefoot.models import Request
    from surefoot.rank import ask_model

    run = engine.Run("agent", "", "", "", None)
    run.masking = Mask().start()
    model = Scripted(lambda r: f"seen {r.messages[0]['text']}")

    async def go(**more):
        engine.current.set(run)
        return await ask_model(model, Request("", [{"role": "user", "text": MAIL, **more}]), "x")

    assert asyncio.run(go()) == f"seen {MAIL}"
    assert MAIL not in sent(model)
    run.masking.files = False
    with pytest.raises(ModelError, match="pictures"):
        asyncio.run(go(files=[{"name": "a.png", "type": "image/png", "data": ""}]))


def test_prompts_for_pictures_are_hidden():
    from surefoot import image_tool

    out = io.BytesIO()
    Image.new("RGB", (8, 8)).save(out, "PNG")
    prompts = []

    def paint(prompt):
        prompts.append(prompt)
        return out.getvalue()

    model = Scripted(
        lambda r: call("make_image", prompt=f"A card for {r.messages[0]['text']}"),
        lambda r: call("make_image", prompt="Red", change=r.messages[-1]["text"].split()[2]),
        "ok",
    )
    result = Agent(model=model, tools=[image_tool(paint, limit=3, ask=False, look=True)], mask=True).run(MAIL)
    assert prompts[0].startswith("A card for <EMAIL_")
    assert len(prompts) == 1
    assert not model.requests[1].messages[-1].get("files")
    assert "Mask(files=True)" in result.messages[4]["text"]


@pytest.mark.files_only
def test_many_programs_make_one_key(tmp_path):
    import subprocess
    import sys

    code = f"from surefoot import Mask; print(Mask().start().hide({MAIL!r}))"
    runs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(8)]
    assert len({r.communicate()[0] for r in runs}) == 1
    assert [f.name for f in (tmp_path / ".surefoot").glob("mask*")] == ["mask.key"]


def test_what_a_finder_saw_is_hidden_as_it_was_written():
    seen = {
        "gan ini dari sutrisno, yang kemarin": ["sutrisno"],
        "kirim ke Blk 412 Ang Mo Kio Avenue 3 #08-115 ya": [("ADDRESS", "Blk 412 Ang Mo Kio Avenue 3 #08-115")],
        "rumah di Dusun Karang RT 03/RW 05 itu": [("ADDRESS", "Dusun Karang RT 03/RW 05")],
    }
    for text, found in seen.items():
        model = Scripted("ok")
        Agent(model=model, mask=Mask(find=lambda t, found=found: found)).run(text)
        for item in found:
            words = item if isinstance(item, str) else item[1]
            left = re.sub(r"<\w+>", "", sent(model))  # the names in their place have digits by chance
            assert words not in left
            assert words.split()[-1] not in left
    # a name with a large letter does not hide the same word in small ones
    model = Scripted("ok")
    Agent(model=model, mask=Mask(find=lambda t: ["Bunga"])).run("Bunga asks about bunga bank")
    assert "bunga bank" in sent(model)


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("Kirim ke Jl. Melati Raya No. 5, Bandung", "Jl. Melati Raya No. 5"),
        ("alamat jl. imam bonjol gg. 4 ya", "jl. imam bonjol gg. 4"),
        ("di Perumahan Griya Asri Blok C3 No. 14.", "Perumahan Griya Asri Blok C3 No. 14"),
        ("di Dusun Karanganyar RT 03/RW 05, dekat", "Dusun Karanganyar RT 03/RW 05"),
        ("ke gang mawar no 3 ya", "gang mawar no 3"),
        ("I live at 14 Maple Street, Leeds", "14 Maple Street"),
        ("to 1600 Elm Road, Apt 4B please", "1600 Elm Road, Apt 4B"),
        ("Tinggal jalan kaki 10 menit", ""),
        ("Jalan tol baru dibuka", ""),
        ("There are 3 cars on the road", ""),
    ],
)
def test_streets_need_no_model(text, found, monkeypatch):
    from surefoot import reading

    class Nothing:
        def predict_entities(self, *_, **__):
            return []

    monkeypatch.setattr(reading, "_gliner", lambda name: Nothing())
    assert [t for _, t in reading.finder("gliner/x")(text)] == ([found] if found else [])


@pytest.mark.parametrize(
    ("found", "name"),
    [("Pak Joko", "Joko"), ("our manager", ""), ("Laptop saya", ""), ("Bapak dan ibu", ""),
     ("dr. Ani Wijaya", "Ani Wijaya"),
     ("Dan Brown", "Dan Brown"), ("Goh Shu Min", "Goh Shu Min"), ("Mr Gan", "Gan"), ("Dokter", "")],
)  # fmt: skip
def test_titles_are_no_names(found, name):
    from surefoot.reading import _only_name

    assert _only_name(found) == name
