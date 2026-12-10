# Analisis Sentimen Ulasan Aplikasi Vidio (Deep Learning, Transformer)

Tugas Informatika Sosial: sistem analisis sentimen ulasan Google Play aplikasi **Vidio**.
Ulasan bintang 1 dilabeli **negatif**, ulasan bintang 5 dilabeli **positif**, datanya diseimbangkan,
lalu dilatih model **Transformer (arsitektur BERT)** dan disajikan lewat web: input teks → tombol → hasil prediksi + keyakinan.

## Ringkasan hasil

| Item | Nilai |
|---|---|
| Data mentah | 70.291 ulasan bintang 1 + 137.152 ulasan bintang 5 |
| Data seimbang | **63.175 negatif + 63.175 positif = 126.350 ulasan** |
| Pembagian data | train 101.080 · validasi 12.635 · uji 12.635 (80/10/10, stratified) |
| Model | Transformer encoder BERT (4 layer, hidden 256, 4 attention head, 7,36 juta parameter) |
| Akurasi data uji | **91,07%** |
| Precision / Recall / F1 (macro) | 91,07% / 91,07% / 91,07% |
| Lama training | 18,6 menit (CPU, 3 epoch) |

Confusion matrix data uji (12.635 ulasan):

| | Prediksi negatif | Prediksi positif |
|---|---|---|
| **Asli negatif** | 5.765 | 553 |
| **Asli positif** | 575 | 5.742 |

Grafik ada di `hasil/confusion_matrix.png` dan `hasil/kurva_training.png`.

---

## Struktur folder

```
sentimen-vidio/
├── app.py                      ← WEB (Flask): input teks, tombol, hasil prediksi, keyakinan
├── preprocessing.py            ← fungsi pembersihan teks (dipakai training DAN web)
├── templates/index.html        ← tampilan halaman web
├── static/style.css
├── model/                      ← MODEL TERSIMPAN (format HuggingFace), dimuat oleh web
├── data/
│   ├── mentah/                 ← file asli bintang 1 & bintang 5
│   ├── dataset_seimbang.xlsx   ← hasil pelabelan + penyeimbangan (juga .csv)
│   └── train.csv, val.csv, test.csv
├── training/
│   ├── persiapan_data.py       ← Langkah 1: label + bersihkan + seimbangkan + split
│   ├── train_transformer.py    ← Langkah 2: latih model Transformer
│   ├── finetune_indobert_colab.ipynb ← (opsional) fine-tune IndoBERT di Google Colab
│   └── ekspor_model_web.py     ← (opsional) ekspor model ke web statis
├── web_statis/                 ← versi web tanpa server Python (model jalan di browser)
├── hasil/                      ← metrik, classification report, grafik
└── requirements.txt
```

---

## Cara menjalankan web (langkah demi langkah)

Model sudah terlatih dan tersimpan di folder `model/`, jadi **tidak perlu training ulang** untuk menjalankan web.

1. **Pastikan Python 3.10 atau lebih baru** sudah terpasang (`python --version`).
2. **Buka terminal di folder proyek** ini (folder yang berisi `app.py`).
3. **(Disarankan) buat virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```
4. **Pasang library:**
   ```bash
   pip install -r requirements.txt
   ```
   (PyTorch ukurannya cukup besar, tunggu sampai selesai.)
5. **Jalankan web:**
   ```bash
   python app.py
   ```
   Tunggu sampai muncul `Model siap: ...` dan `Running on http://127.0.0.1:5000`.
6. **Buka browser** ke **http://127.0.0.1:5000**, tulis ulasan, klik **Analisis**.
   Hasil yang tampil: label **Positif/Negatif**, **keyakinan (%)**, dan peluang tiap kelas.

### API (bonus)
Web juga menyediakan endpoint JSON:
```bash
curl -X POST http://127.0.0.1:5000/api/prediksi -H "Content-Type: application/json" -d "{\"teks\": \"iklannya kebanyakan\"}"
```
Respons: `{"label": "negatif", "keyakinan": 97.48, "probabilitas": {"negatif": 97.48, "positif": 2.52}, ...}`

### Versi web statis (tanpa Python)
Folder `web_statis/` berisi web yang sama, tetapi model Transformer-nya dijalankan langsung di browser
(forward pass BERT ditulis ulang di `sentimen.js`, bobot dikompres int8). Hasilnya sudah dicek identik
dengan PyTorch: 0 perbedaan label pada 1.505 teks uji. Cara buka secara lokal:
```bash
cd web_statis
python -m http.server 8000
```
lalu buka http://127.0.0.1:8000 (tidak bisa dibuka dengan klik dua kali file HTML, karena browser memblokir pemuatan model dari `file://`).

---

## Penjelasan alur sistem

```
Ulasan bintang 1 & 5 → pelabelan → preprocessing → buang duplikat & konflik → undersampling (seimbang)
→ split train/val/test → tokenisasi WordPiece → Transformer encoder (self-attention) → softmax
→ evaluasi → simpan model → dimuat web → prediksi + keyakinan
```

### Langkah 1 — Pelabelan dan data seimbang (`training/persiapan_data.py`)

| Tahap | Negatif (bintang 1) | Positif (bintang 5) |
|---|---|---|
| Data mentah | 70.291 | 137.152 |
| Setelah dibersihkan & buang teks tidak valid | 69.911 | 133.562 |
| Setelah buang duplikat | 64.022 | 68.361 |
| Setelah buang 847 teks konflik | 63.175 | 67.514 |
| **Setelah undersampling (seimbang)** | **63.175** | **63.175** |

- **Pelabelan:** bintang 1 → `negatif` (label_id 0), bintang 5 → `positif` (label_id 1).
- **Teks tidak valid** = setelah dibersihkan kosong, kurang dari 2 karakter, atau tanpa huruf latin (misalnya ulasan yang isinya hanya emoji 👍 atau huruf Korea).
- **Duplikat dibuang** karena banyak ulasan identik (contoh: "bagus" muncul 7.924 kali di bintang 5). Kalau tidak dibuang, teks yang sama bisa masuk ke data latih dan data uji sekaligus, sehingga akurasi jadi terlalu optimis.
- **Teks konflik dibuang**: teks yang muncul di bintang 1 *dan* bintang 5 (misalnya "ok", "bagus" yang ternyata ada juga di bintang 1). Label teks seperti ini tidak jelas.
- **Penyeimbangan:** *random undersampling*. Kelas positif (lebih banyak) diambil acak sebanyak jumlah kelas negatif (`random_state=42`), sehingga jumlahnya **sama persis**. Undersampling dipilih (bukan oversampling) karena data negatif sudah sangat banyak dan tidak perlu menduplikasi data.
- **Split:** 80% train, 10% validasi (untuk memilih epoch terbaik), 10% uji (hanya untuk evaluasi akhir). *Stratified*, jadi proporsi 50:50 tetap terjaga di tiap bagian.

### Langkah 2 — Preprocessing (`preprocessing.py`)

Pembersihannya **sengaja ringan**: huruf kecil, buang URL/mention, buang emoji & simbol, huruf berulang
dirapikan ("bagusss" → "bagus"), tanda baca berulang dirapikan ("!!!" → "!").
**Tidak** dilakukan stemming atau penghapusan stopword, karena Transformer membaca konteks kalimat utuh.
Kata seperti "tidak", "gak", "tapi" termasuk stopword padahal sangat menentukan sentimen
("bagus" vs "tidak bagus"). Fungsi yang sama dipakai di web, jadi input pengguna diproses persis seperti data latih.

### Langkah 3 — Model Transformer (`training/train_transformer.py`)

- **Tokenizer WordPiece** (vocab 16.000) dilatih dari teks data latih, jadi kata gaul yang sering muncul di ulasan
  ("nyesel", "ngelag", "gajelas", "mantull") langsung jadi satu token. Kata yang jarang dipecah jadi sub-kata,
  misalnya "ngebuffering" → `ngeb ##uff ##ering`, sehingga tidak ada kata yang benar-benar "tidak dikenal".
- **Arsitektur:** `BertForSequenceClassification`. Token → embedding (kata + posisi) → **4 layer Transformer encoder**
  (multi-head self-attention 4 head + feed-forward 1.024) → vektor `[CLS]` → layer klasifikasi → **softmax** 2 kelas.
- **Self-attention** membuat tiap kata "melihat" semua kata lain di kalimat. Contoh: pada
  "udah bayar premium **tapi** buffering terus", kata "tapi" membalik makna bagian depan kalimat.
  Inilah kelebihan Transformer dibanding metode klasik seperti SVM/Naive Bayes yang hanya menghitung kata.
- **Hyperparameter:** max 128 token, batch 64, learning rate 3e-4 (AdamW, warmup 6%, linear decay), 3 epoch, dropout 0,1.
  Model terbaik dipilih dari F1 validasi tertinggi.
- **Keyakinan** = peluang softmax kelas yang dipilih. Contoh: negatif 97,48% dan positif 2,52% → prediksi negatif dengan keyakinan 97,48%.

| Epoch | Akurasi validasi | F1 validasi |
|---|---|---|
| 1 | 89,58% | 89,57% |
| 2 | 89,89% | 89,88% |
| 3 | 90,22% | 90,22% |

### Langkah 4 — Model disimpan dan dipakai web (`app.py`)

Setelah training, model disimpan dengan `save_pretrained("model")` (file `model.safetensors`, `config.json`,
`tokenizer.json`). Saat `app.py` dijalankan, model dimuat **sekali** ke memori. Setiap kali tombol Analisis ditekan:
teks → `bersihkan_teks()` → tokenizer → model → softmax → label + keyakinan → ditampilkan di halaman.

---

## Opsi: memakai IndoBERT (model pretrained) lewat Google Colab

Model bawaan di atas dilatih **dari nol** (tanpa pretraining). Kalau ingin memakai model pretrained bahasa Indonesia
**IndoBERT** (`indobenchmark/indobert-base-p1`, 12 layer, ±124 juta parameter), yang biasanya sedikit lebih akurat:

1. Buka https://colab.research.google.com → **File → Upload notebook** → pilih `training/finetune_indobert_colab.ipynb`.
2. **Runtime → Change runtime type → T4 GPU** → Save.
3. **Runtime → Run all**. Saat diminta, upload `data/train.csv`, `data/val.csv`, `data/test.csv`.
4. Tunggu ±10–20 menit. File `model_indobert.zip` akan ter-download.
5. Hapus isi folder `model/` di proyek ini, lalu **ekstrak isi `model_indobert.zip` ke folder `model/`**.
6. Jalankan ulang `python app.py`. Web otomatis memakai IndoBERT tanpa mengubah kode
   (nama model & akurasinya juga otomatis tampil di halaman).

Catatan: IndoBERT berukuran ±500 MB, jadi tidak bisa dipakai di versi `web_statis/`.

## Menjalankan ulang seluruh proses dari awal (opsional)

```bash
python training/persiapan_data.py      # ±1 menit
python training/train_transformer.py   # ±20 menit di CPU, jauh lebih cepat dengan GPU
python training/ekspor_model_web.py    # opsional, untuk web_statis/
python app.py
```
Karena memakai `random_state=42`, hasil pembagian data akan sama. Akurasi bisa sedikit berbeda (±0,5%) tergantung perangkat.

---

## Keterbatasan

- **Label dari bintang tidak selalu sama dengan isi ulasan.** Ada ulasan bintang 5 yang isinya keluhan
  (contoh di data uji: "kok gak ada channel antv nya?") dan ulasan bintang 1 yang isinya pujian ("yang bagus donk").
  Dari pengecekan sampel salah prediksi, banyak yang berasal dari kasus seperti ini, atau dari ulasan yang terlalu
  pendek/ambigu ("film xx", "cara bayarnya gmn").
- **Ulasan campuran** seperti "sejauh ini lumayan tapi saya sangat kecewa..." kadang masih salah ditebak.
- **Ulasan positif cenderung lebih pendek** (median 6 kata) daripada negatif (median 11 kata),
  jadi ulasan positif yang panjang dan detail kadang lebih sulit ditebak.
- **Hanya 2 kelas.** Ulasan netral (bintang 2–4 tidak dipakai) tetap akan dipaksa masuk positif atau negatif.
- **Sarkasme** ("mantap, buffering terus 👍") masih sulit dideteksi.
