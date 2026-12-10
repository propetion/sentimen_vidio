"""
Pembersihan teks ulasan.

Dipakai di DUA tempat supaya konsisten:
  1. saat menyiapkan dataset & training model
  2. saat web menerima input dari pengguna

Pembersihannya sengaja ringan (tanpa stemming / hapus stopword),
karena model Transformer justru butuh konteks kalimat yang utuh.
Kata seperti "tidak" atau "gak" itu stopword, tapi penting untuk sentimen.
"""
import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"@\w+")
_BUKAN_HURUF = re.compile(r"[^a-z0-9\s.,!?']")  # buang emoji, simbol, huruf non-latin
_HURUF_BERULANG = re.compile(r"([a-z])\1{2,}")  # "bagusss" -> "bagus"
_TANDA_BERULANG = re.compile(r"([.,!?'])\1+")   # "!!!" -> "!"
_SPASI = re.compile(r"\s+")


def bersihkan_teks(teks: str) -> str:
    if teks is None:
        return ""
    t = str(teks).lower()
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = _BUKAN_HURUF.sub(" ", t)
    t = _HURUF_BERULANG.sub(r"\1", t)
    t = _TANDA_BERULANG.sub(r"\1", t)
    t = _SPASI.sub(" ", t).strip()
    return t


def teks_valid(teks: str) -> bool:
    """Minimal 2 karakter dan mengandung huruf latin."""
    return len(teks) >= 2 and re.search(r"[a-z]", teks) is not None
