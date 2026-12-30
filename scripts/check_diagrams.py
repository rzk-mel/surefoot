"""Measure how well a model reads flowcharts that are pictures, as Knowledge(read_images=...) asks it to.

pip install pillow
python scripts/check_diagrams.py gemini-3.5-flash-lite

Every arrow counts. Flowcharts that are drawn with the shapes of Word, PowerPoint or Excel need no model: surefoot reads
their arrows out of the file.
"""

import asyncio
import io
import math
import re
import sys
import time
from itertools import pairwise

from PIL import Image, ImageDraw, ImageFont

from surefoot import File
from surefoot.files import pack
from surefoot.knowledge import _WRITE_DOWN
from surefoot.models import Request, find
from surefoot.rank import ask_model

# Boxes with their place (column, row), and arrows with what is written on them. A question gets a diamond.
CHARTS = {
    "straight": (
        {"Order arrives": (0, 0), "Check stock": (0, 1), "Pack parcel": (0, 2), "Send parcel": (0, 3)},
        [("Order arrives", "Check stock", ""), ("Check stock", "Pack parcel", ""), ("Pack parcel", "Send parcel", "")],
    ),
    "one decision": (
        {"Ajukan cuti": (0, 0), "Atasan setuju?": (0, 1), "HR mencatat": (0, 2), "Cuti ditolak": (1, 1)},
        [("Ajukan cuti", "Atasan setuju?", ""), ("Atasan setuju?", "HR mencatat", "Ya"),
         ("Atasan setuju?", "Cuti ditolak", "Tidak")],
    ),
    "two decisions": (
        {"Terima tagihan": (0, 0), "Jumlah cocok?": (0, 1), "Kirim balik": (1, 1), "Di atas 10 juta?": (0, 2),
         "Direktur tanda tangan": (1, 2), "Bayar": (0, 3)},
        [("Terima tagihan", "Jumlah cocok?", ""), ("Jumlah cocok?", "Kirim balik", "Tidak"),
         ("Jumlah cocok?", "Di atas 10 juta?", "Ya"), ("Di atas 10 juta?", "Direktur tanda tangan", "Ya"),
         ("Di atas 10 juta?", "Bayar", "Tidak")],
    ),
    "a way back": (
        {"Write code": (0, 0), "Run tests": (0, 1), "All green?": (0, 2), "Release": (0, 3), "Fix it": (1, 2)},
        [("Write code", "Run tests", ""), ("Run tests", "All green?", ""), ("All green?", "Release", "Yes"),
         ("All green?", "Fix it", "No"), ("Fix it", "Run tests", "")],
    ),
    "three ways": (
        {"Call comes in": (1, 0), "Which topic?": (1, 1), "Sales": (0, 2), "Support": (1, 2), "Billing": (2, 2),
         "Close ticket": (1, 3)},
        [("Call comes in", "Which topic?", ""), ("Which topic?", "Sales", "new"), ("Which topic?", "Support", "broken"),
         ("Which topic?", "Billing", "invoice"), ("Sales", "Close ticket", ""), ("Support", "Close ticket", ""),
         ("Billing", "Close ticket", "")],
    ),
    "crossing": (
        {"Gudang A": (0, 0), "Gudang B": (2, 0), "Toko Barat": (0, 1), "Toko Timur": (2, 1), "Laporan": (1, 2)},
        [("Gudang A", "Toko Timur", ""), ("Gudang B", "Toko Barat", ""), ("Toko Barat", "Laporan", ""),
         ("Toko Timur", "Laporan", "")],
    ),
}  # fmt: skip
W, H, GAP_X, GAP_Y = 250, 90, 130, 90


def draw(boxes: dict[str, tuple[int, int]], arrows: list[tuple[str, str, str]]) -> bytes:
    columns, rows = (max(place[i] for place in boxes.values()) + 1 for i in (0, 1))
    image = Image.new("RGB", (columns * (W + GAP_X) + 40, rows * (H + GAP_Y) + 40), "white")
    pen, font = ImageDraw.Draw(image), ImageFont.load_default(20)
    middle = {name: (40 + x * (W + GAP_X) + W / 2, 40 + y * (H + GAP_Y) + H / 2) for name, (x, y) in boxes.items()}

    def edge(name: str, to: str) -> tuple[float, float]:
        (x, y), (tx, ty) = middle[name], middle[to]
        level = boxes[name][1] == boxes[to][1]
        high = H / 2 + (12 if name.endswith("?") else 0)
        return (x + math.copysign(W / 2, tx - x), y) if level else (x, y + math.copysign(high, ty - y))

    for start, end, label in arrows:
        (x, y), (tx, ty) = edge(start, end), edge(end, start)
        pen.line((x, y, tx, ty), fill="black", width=3)
        turn = math.atan2(ty - y, tx - x)
        head = [(tx - 16 * math.cos(turn + d), ty - 16 * math.sin(turn + d)) for d in (0.45, -0.45)]
        pen.polygon([(tx, ty), *head], fill="black")
        if label:
            pen.text(((x + tx) / 2 + 8, (y + ty) / 2 - 26), label, fill="black", font=font)
    for name, (x, y) in middle.items():
        if name.endswith("?"):
            around = [(x, y - H / 2 - 12), (x + W / 2, y), (x, y + H / 2 + 12), (x - W / 2, y)]
            pen.polygon(around, fill="white", outline="black", width=3)
        else:
            pen.rectangle((x - W / 2, y - H / 2, x + W / 2, y + H / 2), fill="white", outline="black", width=3)
        pen.text((x, y), name, fill="black", font=font, anchor="mm")
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def bare(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().casefold()


def read_arrows(text: str, names: list[str]) -> dict[tuple[str, str], str]:
    """The arrows in an answer: which box leads to which, and what is written on the way."""
    known, found = {bare(n): n for n in names}, {}
    for line in text.splitlines():
        parts = re.split(r"\s*(?:-+>|→|=>)\s*", line.strip(" -*`."))
        for a, b in pairwise(parts):
            label = re.match(r"[\[(]([^\])]*)[\])]\s*:?\s*", b)
            before = re.search(r"\s*[\[(]([^\])]*)[\])]$", a)
            start = bare(a[: before.start()] if before else re.sub(r"^\s*[\[(][^\])]*[\])]\s*", "", a))
            end = bare(b[label.end() :] if label else re.sub(r"\s*[\[(][^\])]*[\])]$", "", b))
            if start in known and end in known:
                found[known[start], known[end]] = bare(label[1] if label else before[1] if before else "")
    return found


async def main(name: str) -> bool:
    model, right, total, wrong, labels, written = find(name), 0, 0, 0, 0, 0
    model.check()
    for title, (boxes, arrows) in CHARTS.items():
        started = time.perf_counter()
        file = pack(File(draw(boxes, arrows), "chart.png"))
        ask = Request(_WRITE_DOWN, [{"role": "user", "text": "The picture:", "files": [file]}])
        text = await ask_model(model, ask, "read_image")
        found = read_arrows(text, list(boxes))
        real = {(a, b): bare(label) for a, b, label in arrows}
        hits = real.keys() & found.keys()
        right, total, wrong = right + len(hits), total + len(real), wrong + len(found.keys() - real.keys())
        labels += sum(found[h] == real[h] for h in hits if real[h])
        written += sum(bool(v) for v in real.values())
        print(f"{title}: {len(hits)} of {len(real)} arrows, {len(found.keys() - real.keys())} that are not there, "
              f"{time.perf_counter() - started:.0f}s", flush=True)  # fmt: skip
        if len(hits) < len(real) or found.keys() - real.keys():
            print("    " + text.strip().replace("\n", "\n    ")[:900])
    print(f"\n{name}: {right} of {total} arrows, {labels} of {written} words on them, {wrong} that are not there")
    return right >= 0.8 * total and wrong <= 0.1 * total


if __name__ == "__main__":
    sys.exit(not asyncio.run(main(sys.argv[1])))
