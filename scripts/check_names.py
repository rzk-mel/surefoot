"""Measure how many names and addresses a finder sees, and what it hides by mistake. Downloads its model once.

pip install "surefoot[names] @ git+https://github.com/rzk-mel/surefoot"
python scripts/check_names.py gliner/urchade/gliner_multi_pii-v1

Everything here is made up. Names, addresses and sentences are in two halves: settings may be chosen with the first one
only, so that the result of the second one is what you can expect with texts of your own.
"""

import asyncio
import random
import re
import sys
import time
from collections import Counter

from surefoot import Mask

NAMES = {
    "Indonesia": """Siti Rahmawati, Joko Prasetyo, Agus Setiawan, Ratna Kusuma, Hendra Gunawan, Bayu Saputra, Wulan
        Lestari, Dimas Anggara, Fitri Handayani, Rizky Ramadhan, Nur Aini, Slamet Riyadi, Yuliana Puspita, Eko Nugroho,
        Intan Permatasari, Galih Pratama, Sri Wahyuni, Teguh Santoso""",
    "Bali, Batak, Papua and others": """I Made Wirawan, Ni Luh Ayu Darmayanti, Ni Komang Sulastri, Tigor Simanjuntak,
        Marlina Sihombing, Bonar Hutagalung, Andi Baso Makkasau, Daeng Ruslan, Yohanes Wenda, Maria Kogoya, Asep
        Sunandar, Euis Komariah, Cut Meutia Zahra, Teuku Iskandar, Fransiska Tanamal, Oktovianus Mofu""",
    "one word": "Suharjono, Wagiman, Tukinem, Sumarni, Mulyadi, Paijo, Rusmini, Kartono, Sutrisno, Ngatinah",
    "Chinese": """Mei Ling Tan, Lim Wei Jie, Tan Ah Kow, Chen Xiaoming, Liem Swan Hoo, Wong Siew Fong, Ong Kian Hock,
        Zhang Lihua, Goh Shu Min, Handoko Tjahjono""",
    "Malaysia, India and Arabia": """Ahmad Faizal bin Ismail, Nurul Izzah binti Hassan, Rajesh Kumar, Priya
        Subramaniam, Muthu Krishnan, Lakshmi Devi Nair, Omar Al-Farouq, Fatimah Az-Zahra, Khalid bin Walid, Anjali
        Mehta""",
    "Thailand, Vietnam and the Philippines": """Somchai Wongsakul, Nattaporn Srisai, Nguyen Van Thanh, Tran Thi Mai,
        Pham Duc Long, Maria Clara Santos, Jose Dela Cruz, Rodrigo Bautista, Anong Charoensuk, Le Quang Huy""",
    "Europe, Africa and America": """Olivia Bennett, Daniel Okafor, Hans-Peter Vogel, Chiara Ricci, Siobhan O'Connor,
        Kwame Mensah, Lars Lindqvist, Camille Lefevre, Amara Nwosu, Diego Fernandez, Grace Whitfield, Tom Hargreaves""",
}
ADDRESSES = """Jl. Melati Raya No. 5 | Jalan Kenanga 12 | Gang Mawar II No. 8 | Jl. Jend. Sudirman Kav. 52 |
    Perumahan Griya Asri Blok C3 No. 14 | Jl. Raya Bogor KM 27 | Dusun Karanganyar RT 03/RW 05 | Komplek Permata
    Indah B-17 | Jl. Diponegoro 88A | Jl. Imam Bonjol Gg. 4 | 14 Maple Street | 221 Kingsway Avenue | Blk 412 Ang Mo Kio
    Avenue 3 #08-115 | 27 Jalan Ampang | Lot 15, Jalan Bukit Bintang | 8 Orchard Boulevard | 1600 Elm Road, Apt 4B |
    5 Rue de la Gare | Hauptstrasse 21 | 73 Soi Sukhumvit 11"""
# {n} and {m} are names, {a} is an address. "low" is written in small letters, "caps" in large ones.
TEXTS = {
    "messages": r"""Halo, saya {n}, mau tanya pesanan saya yang kemarin.
Tolong sampaikan ke Pak {n} kalau barangnya sudah datang.
Bu {n} sudah transfer kemarin sore ya.
Kak, ini atas nama {n}, bukan {m}.
Selamat pagi, dengan {n} dari bagian gudang.
Nama saya {n}, tolong dibantu untuk penggantian barang.
Hi, this is {n}. My parcel has not arrived yet.
Could you forward this to {n} in the finance team?
{n} told me that {m} would call me back today.
My name is {n} and I would like to cancel my order.
Encik {n} akan datang esok pagi untuk ambil barang.
Yang komplain itu {n}, sudah tiga kali telepon minggu ini.""",
    "letters and reports": r"""Rapat dipimpin oleh {n} dan dihadiri {m}.
Kontrak ditandatangani {n} pada hari Senin di Jakarta.
Dengan hormat,\n\nSaya yang bertanda tangan di bawah ini, {n}, mengajukan cuti selama tiga hari.
Menurut {n}, kepala cabang, penjualan naik karena harga baru.
The report was written by {n} and checked by {m}.
Dear {n},\n\nThank you for your letter of 3 May. We are sorry for the delay.\n\nKind regards,\n{m}
According to the minutes, {n} disagreed with the budget.
The witness, {n}, said that the door was open.
Pasien {n} datang dengan keluhan batuk selama dua minggu.
Terdakwa {n} didampingi penasihat hukumnya, {m}.""",
    "addresses": r"""Tolong kirim ke {n} di {a}, Bandung.
Alamat saya {a}, dekat masjid.
Rumahnya di {a}, pagar hijau.
I live at {a}, please ring twice.
Please send the invoice to {n}, {a}.
Kami pindah ke {a} sejak bulan lalu.
Penerima: {n}\nAlamat: {a}, Surabaya
Our driver is waiting at {a}.""",
    "tables and forms": r"""nama,kota,status\n{n},Solo,lunas\n{m},Medan,belum
Name: {n}\nPosition: Sales\nManager: {m}
| Pelanggan | Barang | Jumlah |\n|---|---|---|\n| {n} | Teh | 3 |\n| {m} | Kopi | 5 |
{{"customer": {{"name": "{n}", "city": "Leeds"}}, "contact": "{m}"}}
1. {n} - hadir\n2. {m} - izin
From: {n}\nTo: {m}\nSubject: Stock""",
    "low": r"""ini nomor hp nya mas {n} ya kak
tolong bilangin ke mbak {n} pesenannya udah siap
gan ini dari {n}, yang kemarin pesen kopi
transfer atas nama {n} ya min
hi its {n}, any news about my refund?
can u ask {n} to call me pls
kemarin {n} sama {m} udah ke kantor
rumah saya di {a} ya pak""",
    "caps": r"""KARTU PELANGGAN\nNAMA : {n}\nKOTA : SOLO
SURAT JALAN\nPENERIMA: {n}\nALAMAT: {a}
INVOICE\nBILL TO: {n}\n{a}
DAFTAR HADIR\n1 {n}\n2 {m}""",
    "in a long text": r"""{long} Setelah itu {n} menutup rapat. {long}
{long} The keys are with {n} until Friday. {long}""",
}
LONG = """Penjualan bulan ini naik sedikit dibanding bulan lalu, terutama untuk teh dan kopi. Gudang sudah penuh sejak
    minggu kedua, jadi pengiriman baru ditunda. Harga dari pemasok berubah dua kali, dan sebagian barang datang dalam
    keadaan rusak. Tim sepakat untuk memeriksa stok setiap hari Jumat dan melaporkan hasilnya hari Senin."""
CLEAN = r"""Harga kopi naik lima persen bulan ini.
The invoice has to be paid within thirty days.
Stok teh tinggal tiga, tolong pesan lagi.
Reset your password on the settings page.
Bunga bank naik jadi enam persen.
Kami buka setiap hari dari Senin sampai Sabtu.
Kantor pusat ada di Jakarta, cabang di Surabaya dan Medan.
Mohon tunggu, admin kami akan segera membalas.
Selamat pagi kak, ada yang bisa dibantu?
Pelanggan diminta membawa kartu dan bukti bayar.
Our manager will call you back tomorrow.
Please ask the driver to wait at the gate.
Python and Java are both used in this project.
Samsung dan Xiaomi sama-sama turun harga.
The meeting in Singapore was moved to March.
Bawang merah, cabai rawit, dan kunyit habis.
Garuda Indonesia terbang ke Tokyo setiap hari.
Error 404: the page was not found.
Dokter menyarankan istirahat selama dua hari.
Ibu hamil sebaiknya tidak minum kopi berlebihan.
Bapak dan ibu dipersilakan masuk ke ruang tunggu.
Buku Budi Pekerti untuk kelas empat sudah habis.
Hari Raya Idul Fitri jatuh pada bulan April.
The customer said that the box was empty.
Bank Mandiri dan BCA tutup hari ini.
Pembayaran lewat GoPay dan OVO bisa langsung diproses.
Ukuran S, M, dan L masih ada, XL kosong.
status,jumlah\nlunas,12\nbelum,3
Name:\nPosition:\nManager:
SURAT JALAN\nTANGGAL: 3 MEI\nJUMLAH: 12 DUS
The Amazon warehouse opens at six.
Merdeka Coffee sells beans from Toraja and Gayo.
Kak, barangnya warna mawar atau melati?
Setiap karyawan mendapat cuti dua belas hari.
Presiden meresmikan jalan tol baru kemarin.
Please press the green button twice.
Laptop saya mati, minta tolong tim IT.
Teh melati dan kopi Aceh paling laku.
We ship to Malaysia, Thailand and Vietnam.
Penjual wajib mengganti barang yang rusak.
kak ini masih ada stok nya ga ya
barang saya kok belum nyampe juga sih
min mau tanya ongkir ke bandung berapa
is the blue one still in stock?
makasih banyak ya kak, mantap
tinggal jalan kaki 10 menit dari stasiun
udah saya bayar tadi pagi jam 9
pls send me the tracking number
yang kopi susu dua, tehnya satu aja
kapan buka lagi tokonya, minggu tutup ya?"""


def halves(things: list[str]) -> tuple[list[str], list[str]]:
    return things[::2], things[1::2]


def split(text: str, by: str) -> list[str]:
    return [" ".join(t.split()) if by != "\n" else t.replace("\\n", "\n") for t in text.split(by)]


def cases(half: int) -> list[tuple[str, str, list[tuple[str, str]]]]:
    """Kind of text, the text, and what has to be hidden in it, with where it comes from."""
    luck = random.Random(half)
    people = [(name, home) for home, text in NAMES.items() for name in halves(split(text, ","))[half]]
    places = halves(split(ADDRESSES, "|"))[half]
    made = []
    for kind, texts in TEXTS.items():
        for text in halves(split(texts, "\n"))[half]:
            for _ in range(6):
                (n, home), (m, other) = luck.sample(people, 2)
                a = luck.choice(places)
                if kind in ("low", "caps"):
                    n, m, a = (t.lower() if kind == "low" else t.upper() for t in (n, m, a))
                private = [(value, about) for slot, value, about in
                           (("{n}", n, home), ("{m}", m, other), ("{a}", a, "address")) if slot in text]  # fmt: skip
                made.append((kind, text.format(n=n, m=m, a=a, long=" ".join([" ".join(LONG.split())] * 4)), private))
    return made


def gone(private: str, hidden: str) -> bool:
    """No part of it is left. Short words such as bin and No. tell nothing."""
    words = [w for w in re.findall(r"[^\W\d_]{4,}", private) if w.lower() not in _COMMON] or [private]
    return not any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", hidden) for w in words)


_COMMON = {"jalan", "gang", "blok", "raya", "street", "avenue", "road", "boulevard", "perumahan", "komplek", "dusun",
           "jend", "strasse", "gare", "binti"}  # fmt: skip


async def measure(mask: Mask, half: int, show: bool) -> tuple[float, float]:
    seen, total, wrong = Counter[str](), Counter[str](), 0
    for kind, text, private in cases(half):
        m = mask.start()
        await m.learn(text)
        hidden = m.hide(text)
        for value, home in private:
            ok = gone(value, hidden)
            for group in ("all", kind, home):
                seen[group] += ok
                total[group] += 1
            if not ok and show:
                print(f"  missed {value!r} in {hidden[-90:]!r}")
    clean = halves(split(CLEAN, "\n"))[half]
    for text in clean:
        m = mask.start()
        await m.learn(text)
        if (hidden := m.hide(text)) != text:
            wrong += 1
            print(f"  hidden by mistake: {hidden!r}")
    for group, count in total.items():
        print(f"  {seen[group]:4} of {count:4}  {seen[group] / count:4.0%}  {group}")
    print(f"  {wrong} of {len(clean)} texts without names were changed", flush=True)
    return seen["all"] / total["all"], wrong / len(clean)


async def main(model: str) -> bool:
    mask, started = Mask(find=model), time.perf_counter()
    print("first half, for choosing settings")
    await measure(mask, 0, "-v" in sys.argv)
    print("second half, which no setting was chosen with")
    seen, wrong = await measure(mask, 1, "-v" in sys.argv)
    print(f"{time.perf_counter() - started:.0f} seconds with loading")
    return seen >= LEAST and wrong <= 0.2


LEAST = 0.85

if __name__ == "__main__":
    sys.exit(not asyncio.run(main(sys.argv[1])))
