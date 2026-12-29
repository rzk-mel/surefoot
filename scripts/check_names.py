"""Measure how many names and addresses a finder sees in Indonesian, English and Malay texts. Downloads its model once.

pip install gliner sentencepiece tiktoken protobuf
python scripts/check_names.py gliner/urchade/gliner_multi_pii-v1
"""

import sys
import time

from surefoot import Mask

# Everything here is made up.
TEXTS = [
    ("Halo, saya Siti Rahmawati, mau tanya pesanan saya.", ["Siti Rahmawati"]),
    ("Tolong kirim ke Pak Joko Prasetyo di Jl. Melati Raya No. 5, Bandung.", ["Joko Prasetyo", "Melati Raya"]),
    ("Bu Dewi sudah transfer kemarin sore.", ["Dewi"]),
    ("Penerima: Agus Setiawan\nAlamat: Jalan Kenanga 12, Surabaya", ["Agus Setiawan", "Kenanga"]),
    ("Rapat dipimpin oleh Ratna Kusuma dan Hendra Gunawan.", ["Ratna Kusuma", "Hendra Gunawan"]),
    ("ini nomor hp nya mas bayu ya kak", ["bayu"]),
    ("Kontrak ditandatangani I Made Wirawan pada hari Senin.", ["Made Wirawan"]),
    ("My name is Olivia Bennett and I live at 14 Maple Street, Leeds.", ["Olivia Bennett", "Maple Street"]),
    ("Please forward this to Daniel Okafor in the finance team.", ["Daniel Okafor"]),
    ("The parcel for Mei Ling Tan came back.", ["Mei Ling Tan"]),
    ("Nama saya Ahmad Faizal bin Ismail, dari Johor Bahru.", ["Ahmad Faizal"]),
    ("Encik Rajesh Kumar akan datang esok.", ["Rajesh Kumar"]),
]
CLEAN = [
    "Harga kopi naik lima persen bulan ini.",
    "The invoice has to be paid within thirty days.",
    "Stok teh tinggal tiga, tolong pesan lagi.",
    "Reset your password on the settings page.",
]

mask = Mask(find=sys.argv[1])
seen = total = wrong = 0
started = time.perf_counter()
for text, private in TEXTS:
    m = mask.start()
    m.found["NAME"].parts = False
    for find in m.finders:
        for kind, name in find(text):
            m.found["ADDRESS" if kind == "ADDRESS" else "NAME"].add(name)
    hidden = m.hide(text)
    missed = [p for p in private if p in hidden]
    seen, total = seen + len(private) - len(missed), total + len(private)
    print(f"{'ok    ' if not missed else 'MISSED'} {hidden!r}" + (f"  {missed}" if missed else ""))
for text in CLEAN:
    found = [f for find in mask.finders for f in find(text)]
    wrong += bool(found)
    print(f"{'ok    ' if not found else 'WRONG '} {text!r} {found or ''}")
print(f"\n{seen} of {total} hidden, {wrong} of {len(CLEAN)} texts without names changed, "
      f"{time.perf_counter() - started:.1f}s with loading")  # fmt: skip
sys.exit(seen < total * 0.7)
