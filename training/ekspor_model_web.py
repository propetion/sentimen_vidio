"""
LANGKAH 4 (opsional) — Ekspor model ke format web statis (jalan 100% di browser)

Mengubah folder model/ (PyTorch) menjadi:
  web_statis/model_web.txt   bobot Transformer (int8 per baris, ~4x lebih kecil), disimpan base64
  web_statis/vocab.json      kosakata WordPiece

Bobot 2D (embedding & dense) disimpan int8 + skala float32 per baris,
bias & LayerNorm tetap float32. Forward pass BERT-nya ditulis ulang di
web_statis/sentimen.js, jadi tidak butuh server Python sama sekali.

Hanya untuk model bawaan (BERT kecil). IndoBERT terlalu besar untuk cara ini.

Jalankan dari folder utama proyek:
    python training/ekspor_model_web.py
"""
import base64
import json
import os
import struct

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "model")
OUT = os.path.join(ROOT, "web_statis")
os.makedirs(OUT, exist_ok=True)

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
cfg = model.config
assert cfg.model_type == "bert", "Ekspor web statis hanya untuk model BERT bawaan."

vocab = [None] * len(tok.get_vocab())
for t, i in tok.get_vocab().items():
    vocab[i] = t
with open(os.path.join(OUT, "vocab.json"), "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, separators=(",", ":"))

tensors, blobs, offset = [], [], 0


def tambah(nama, arr, dtype):
    global offset
    b = arr.astype(dtype).tobytes()
    pad = (-len(b)) % 4
    tensors.append({"nama": nama, "shape": list(arr.shape), "dtype": dtype, "offset": offset, "bytes": len(b)})
    blobs.append(b + b"\0" * pad)
    offset += len(b) + pad


for nama, p in model.state_dict().items():
    w = p.detach().float().numpy()
    if "position_ids" in nama or "token_type_ids" in nama:
        continue
    if w.ndim == 2 and "token_type" not in nama:
        skala = np.abs(w).max(axis=1) / 127.0
        skala[skala == 0] = 1.0
        q = np.clip(np.round(w / skala[:, None]), -127, 127)
        tambah(nama + "#q", q, "int8")
        tambah(nama + "#s", skala, "float32")
    else:
        tambah(nama, w, "float32")

header = json.dumps({
    "config": {
        "vocab_size": cfg.vocab_size, "hidden": cfg.hidden_size, "layers": cfg.num_hidden_layers,
        "heads": cfg.num_attention_heads, "intermediate": cfg.intermediate_size,
        "max_len": cfg.max_position_embeddings, "eps": cfg.layer_norm_eps,
        "id2label": {int(k): v for k, v in cfg.id2label.items()},
    },
    "tensors": tensors,
}).encode("utf-8")
header += b" " * ((-len(header) - 4) % 4)

info_path = os.path.join(MODEL_DIR, "info_model.json")
info = json.load(open(info_path, encoding="utf-8")) if os.path.exists(info_path) else {}
with open(os.path.join(OUT, "info_model.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, ensure_ascii=False, indent=2)

biner = struct.pack("<I", len(header)) + header + b"".join(blobs)
# Disimpan sebagai teks base64 supaya bisa di-hosting di layanan yang hanya menerima file teks
with open(os.path.join(OUT, "model_web.txt"), "w", encoding="ascii") as f:
    f.write(base64.b64encode(biner).decode("ascii"))
print(f"model_web.txt: bobot {len(biner) / 1e6:.1f} MB "
      f"(file base64 {os.path.getsize(os.path.join(OUT, 'model_web.txt')) / 1e6:.1f} MB), vocab {len(vocab)}")
