"""
LANGKAH 3 — Web analisis sentimen ulasan aplikasi Vidio (Flask)

Fitur: input teks -> tombol "Analisis" -> hasil prediksi (positif/negatif) + keyakinan (%)

Model dimuat SEKALI saat server start dari folder model/ (format HuggingFace).
Folder model/ bisa berisi:
  - model Transformer bawaan (hasil training/train_transformer.py), atau
  - model IndoBERT hasil notebook Colab (tinggal timpa isi folder model/)

Jalankan:
    pip install -r requirements.txt
    python app.py
lalu buka http://127.0.0.1:5000
"""
import json
import os

import torch
from flask import Flask, jsonify, render_template, request
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocessing import bersihkan_teks, teks_valid

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.environ.get("MODEL_DIR", os.path.join(BASE, "model"))
MAX_LEN = 128

print(f"Memuat model dari {MODEL_DIR} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.eval()
ID2LABEL = {int(k): str(v).lower() for k, v in model.config.id2label.items()}

info_path = os.path.join(MODEL_DIR, "info_model.json")
INFO_MODEL = {}
if os.path.exists(info_path):
    with open(info_path, encoding="utf-8") as f:
        INFO_MODEL = json.load(f)
print("Model siap:", INFO_MODEL.get("nama", model.config.model_type))

app = Flask(__name__)

CONTOH = [
    "Aplikasinya mantap, streaming bola lancar dan gambarnya jernih",
    "Sudah bayar premium tapi masih buffering terus, kecewa banget",
    "Iklannya kebanyakan, baru nonton sebentar sudah muncul iklan lagi",
    "Filmnya lengkap, harga paketnya juga terjangkau. Recommended!",
]


@torch.no_grad()
def prediksi(teks: str) -> dict:
    bersih = bersihkan_teks(teks)
    if not teks_valid(bersih):
        return {"error": "Teks tidak bisa dianalisis. Tulis ulasan dengan huruf (bukan hanya emoji/simbol)."}
    enc = tokenizer(bersih, truncation=True, max_length=MAX_LEN, return_tensors="pt")
    probs = torch.softmax(model(**enc).logits, dim=-1)[0].tolist()
    idx = max(range(len(probs)), key=lambda i: probs[i])
    return {
        "teks": teks,
        "teks_bersih": bersih,
        "label": ID2LABEL[idx],
        "keyakinan": round(probs[idx] * 100, 2),
        "probabilitas": {ID2LABEL[i]: round(p * 100, 2) for i, p in enumerate(probs)},
    }


@app.route("/", methods=["GET", "POST"])
def index():
    teks, hasil = "", None
    if request.method == "POST":
        teks = request.form.get("teks", "").strip()
        hasil = prediksi(teks) if teks else {"error": "Teks ulasan masih kosong."}
    return render_template("index.html", teks=teks, hasil=hasil, contoh=CONTOH, info=INFO_MODEL)


@app.post("/api/prediksi")
def api_prediksi():
    data = request.get_json(silent=True) or {}
    teks = str(data.get("teks", "")).strip()
    if not teks:
        return jsonify({"error": "Field 'teks' wajib diisi."}), 400
    hasil = prediksi(teks)
    return jsonify(hasil), (400 if "error" in hasil else 200)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
