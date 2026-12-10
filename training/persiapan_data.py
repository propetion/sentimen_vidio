"""
LANGKAH 1 — Persiapan data seimbang

Input : data/mentah/ulasan_bintang1_mentah.xlsx  (bintang 1)
        data/mentah/ulasan_bintang5_mentah.xlsx  (bintang 5)
Output: data/dataset_seimbang.xlsx + .csv
        data/train.csv, data/val.csv, data/test.csv
        hasil/ringkasan_data.json

Alur:
  1. Beri label: bintang 1 -> negatif (0), bintang 5 -> positif (1)
  2. Bersihkan teks (lihat preprocessing.py)
  3. Buang teks kosong / tidak valid
  4. Buang duplikat di masing-masing kelas
  5. Buang teks yang muncul di DUA kelas sekaligus (label konflik)
  6. Undersampling kelas mayoritas -> jumlah negatif = positif
  7. Split stratified 80% train / 10% val / 10% test

Jalankan dari folder utama proyek:
    python training/persiapan_data.py
"""
import json
import os
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from preprocessing import bersihkan_teks, teks_valid  # noqa: E402

SEED = 42
DATA = os.path.join(ROOT, "data")
HASIL = os.path.join(ROOT, "hasil")
os.makedirs(HASIL, exist_ok=True)

ringkasan = {}


def muat(path, bintang, label, label_id):
    df = pd.read_excel(path)
    df = df.rename(columns={df.columns[0]: "ulasan"})[["ulasan"]]
    df["bintang"] = bintang
    df["label"] = label
    df["label_id"] = label_id
    return df


neg = muat(os.path.join(DATA, "mentah", "ulasan_bintang1_mentah.xlsx"), 1, "negatif", 0)
pos = muat(os.path.join(DATA, "mentah", "ulasan_bintang5_mentah.xlsx"), 5, "positif", 1)
ringkasan["1_mentah"] = {"negatif": len(neg), "positif": len(pos)}

hasil_kelas = []
for nama, df in [("negatif", neg), ("positif", pos)]:
    df = df.dropna(subset=["ulasan"]).copy()
    df["ulasan"] = df["ulasan"].astype(str).str.strip()
    df["ulasan_bersih"] = df["ulasan"].map(bersihkan_teks)
    df = df[df["ulasan_bersih"].map(teks_valid)]
    ringkasan.setdefault("2_setelah_bersih_dan_buang_tidak_valid", {})[nama] = len(df)
    df = df.drop_duplicates(subset="ulasan_bersih")
    ringkasan.setdefault("3_setelah_buang_duplikat", {})[nama] = len(df)
    hasil_kelas.append(df)

neg, pos = hasil_kelas
konflik = set(neg["ulasan_bersih"]) & set(pos["ulasan_bersih"])
neg = neg[~neg["ulasan_bersih"].isin(konflik)]
pos = pos[~pos["ulasan_bersih"].isin(konflik)]
ringkasan["4_teks_konflik_dibuang"] = len(konflik)
ringkasan["4_contoh_teks_konflik"] = sorted(konflik, key=len)[:15]
ringkasan["4_setelah_buang_konflik"] = {"negatif": len(neg), "positif": len(pos)}

# Undersampling: ambil acak dari kelas mayoritas sebanyak jumlah kelas minoritas
n = min(len(neg), len(pos))
neg = neg.sample(n=n, random_state=SEED)
pos = pos.sample(n=n, random_state=SEED)
data = pd.concat([neg, pos]).sample(frac=1, random_state=SEED).reset_index(drop=True)
data = data[["ulasan", "ulasan_bersih", "bintang", "label", "label_id"]]
ringkasan["5_seimbang"] = data["label"].value_counts().to_dict()
ringkasan["5_total"] = len(data)

train, temp = train_test_split(data, test_size=0.2, stratify=data["label_id"], random_state=SEED)
val, test = train_test_split(temp, test_size=0.5, stratify=temp["label_id"], random_state=SEED)
ringkasan["6_split"] = {
    nama: {"total": len(d), **d["label"].value_counts().to_dict()}
    for nama, d in [("train", train), ("val", val), ("test", test)]
}

data.to_csv(os.path.join(DATA, "dataset_seimbang.csv"), index=False)
for nama, d in [("train", train), ("val", val), ("test", test)]:
    d.to_csv(os.path.join(DATA, f"{nama}.csv"), index=False)

with pd.ExcelWriter(os.path.join(DATA, "dataset_seimbang.xlsx")) as w:
    data.to_excel(w, sheet_name="dataset_seimbang", index=False)

with open(os.path.join(HASIL, "ringkasan_data.json"), "w", encoding="utf-8") as f:
    json.dump(ringkasan, f, ensure_ascii=False, indent=2)

print(json.dumps(ringkasan, ensure_ascii=False, indent=2))
