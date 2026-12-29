import io
import json
import random
import time

import httpx
import pytest
from PIL import Image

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


def test_files_are_refused_unless_allowed():
    out = io.BytesIO()
    Image.new("RGB", (8, 8)).save(out, "PNG")
    png = File(out.getvalue(), "a.png")
    agent = Agent(model=Scripted("ok"), mask=True)
    with pytest.raises(SurefootError, match="files"):
        agent.run("look", files=[png])
    model = Scripted("ok")
    agent.copy(model=model, mask=Mask(files=True)).run("look", files=[png])
    assert model.requests[0].messages[0]["files"]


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
    assert "cannot see these files" in result.messages[2]["text"]
    assert "Mask(files=True)" in result.messages[4]["text"]


def test_many_programs_make_one_key(tmp_path):
    import subprocess
    import sys

    code = f"from surefoot import Mask; print(Mask().start().hide({MAIL!r}))"
    runs = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(8)]
    assert len({r.communicate()[0] for r in runs}) == 1
    assert [f.name for f in (tmp_path / ".surefoot").glob("mask*")] == ["mask.key"]
