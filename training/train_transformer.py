"""
LANGKAH 2 — Training model Transformer (arsitektur BERT) untuk analisis sentimen

Model   : BertForSequenceClassification (HuggingFace Transformers)
          4 layer Transformer encoder, hidden 256, 4 attention head
Tokenizer: WordPiece, dilatih dari teks ulasan train set (vocab 16.000)
Output  : folder model/  (format HuggingFace -> dipakai langsung oleh web)
          hasil/metrik_test.json, hasil/classification_report.txt,
          hasil/confusion_matrix.png, hasil/kurva_training.png

Kenapa format HuggingFace? Supaya web cukup memanggil
AutoTokenizer/AutoModelForSequenceClassification.from_pretrained("model").
Model IndoBERT hasil notebook Colab juga formatnya sama, jadi bisa ditukar.

Jalankan dari folder utama proyek (setelah persiapan_data.py):
    python training/train_transformer.py
"""
import json
import math
import os
import random
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, precision_recall_fscore_support)
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers, decoders
from tokenizers.processors import TemplateProcessing
from transformers import (BertConfig, BertForSequenceClassification,
                          BertTokenizerFast, get_linear_schedule_with_warmup)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "model")
HASIL = os.path.join(ROOT, "hasil")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(HASIL, exist_ok=True)

# ----------------------------- konfigurasi -----------------------------
SEED = 42
VOCAB_SIZE = 16000
MAX_LEN = 128
BATCH = 64
EPOCHS = 3
LR = 3e-4
WARMUP = 0.06
ID2LABEL = {0: "negatif", 1: "positif"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_df = pd.read_csv(os.path.join(DATA, "train.csv"), keep_default_na=False)
val_df = pd.read_csv(os.path.join(DATA, "val.csv"), keep_default_na=False)
test_df = pd.read_csv(os.path.join(DATA, "test.csv"), keep_default_na=False)
print(f"train={len(train_df)} val={len(val_df)} test={len(test_df)} device={device}")

# ------------------------ 1. latih tokenizer WordPiece ------------------------
tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
tok.normalizer = normalizers.BertNormalizer(lowercase=True)
tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
tok.decoder = decoders.WordPiece()
special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
trainer = trainers.WordPieceTrainer(vocab_size=VOCAB_SIZE, special_tokens=special, min_frequency=2)
tok.train_from_iterator(train_df["ulasan_bersih"].tolist(), trainer=trainer)
tok.post_processor = TemplateProcessing(
    single="[CLS] $A [SEP]",
    pair="[CLS] $A [SEP] $B:1 [SEP]:1",
    special_tokens=[("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))],
)
tokenizer = BertTokenizerFast(tokenizer_object=tok, do_lower_case=True, model_max_length=MAX_LEN,
                              unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                              sep_token="[SEP]", mask_token="[MASK]")
print("vocab:", tokenizer.vocab_size)


def encode(df):
    enc = tokenizer(df["ulasan_bersih"].tolist(), truncation=True, max_length=MAX_LEN)
    return enc["input_ids"], df["label_id"].to_numpy()


tr_ids, tr_y = encode(train_df)
va_ids, va_y = encode(val_df)
te_ids, te_y = encode(test_df)
panjang = np.array([len(x) for x in tr_ids])
print("panjang token p50/p95/p99/max:", np.percentile(panjang, [50, 95, 99]).tolist(), panjang.max())


def batches(ids, y, shuffle):
    """Batch berbasis panjang (bucketing) supaya padding sedikit -> training jauh lebih cepat."""
    idx = np.arange(len(ids))
    if shuffle:
        np.random.shuffle(idx)
    chunk = BATCH * 50
    out = []
    for s in range(0, len(idx), chunk):
        part = sorted(idx[s:s + chunk], key=lambda i: len(ids[i]))
        out += [part[j:j + BATCH] for j in range(0, len(part), BATCH)]
    if shuffle:
        random.shuffle(out)
    for b in out:
        L = max(len(ids[i]) for i in b)
        x = torch.zeros((len(b), L), dtype=torch.long)
        m = torch.zeros((len(b), L), dtype=torch.long)
        for r, i in enumerate(b):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
            m[r, :len(ids[i])] = 1
        yield x.to(device), m.to(device), torch.tensor(y[b], dtype=torch.long).to(device)


# ------------------------------ 2. model ------------------------------
config = BertConfig(
    vocab_size=tokenizer.vocab_size, hidden_size=256, num_hidden_layers=4,
    num_attention_heads=4, intermediate_size=1024, max_position_embeddings=MAX_LEN,
    hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1,
    num_labels=2, id2label=ID2LABEL, label2id=LABEL2ID, pad_token_id=tokenizer.pad_token_id,
)
model = BertForSequenceClassification(config).to(device)
n_param = sum(p.numel() for p in model.parameters())
print(f"parameter: {n_param:,}")

steps_per_epoch = math.ceil(len(tr_ids) / BATCH)
total_steps = steps_per_epoch * EPOCHS
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = get_linear_schedule_with_warmup(opt, int(WARMUP * total_steps), total_steps)


@torch.no_grad()
def prediksi(ids, y):
    model.eval()
    probs, labels = [], []
    for x, m, yy in batches(ids, y, shuffle=False):
        p = torch.softmax(model(input_ids=x, attention_mask=m).logits, dim=-1)
        probs.append(p.cpu().numpy())
        labels.append(yy.cpu().numpy())
    return np.concatenate(probs), np.concatenate(labels)


# ------------------------------ 3. training ------------------------------
riwayat = {"step": [], "train_loss": [], "epoch": [], "val_acc": [], "val_f1": [], "val_loss": []}
best_f1, t0, step = -1.0, time.time(), 0
for ep in range(1, EPOCHS + 1):
    model.train()
    run_loss, n = 0.0, 0
    for x, m, y in batches(tr_ids, tr_y, shuffle=True):
        out = model(input_ids=x, attention_mask=m, labels=y)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        step += 1
        run_loss += out.loss.item(); n += 1
        if step % 100 == 0:
            riwayat["step"].append(step); riwayat["train_loss"].append(run_loss / n)
            el = time.time() - t0
            print(f"ep{ep} step {step}/{total_steps} loss {run_loss / n:.4f} "
                  f"| {el / 60:.1f} mnt, sisa ~{el / step * (total_steps - step) / 60:.1f} mnt", flush=True)
            run_loss, n = 0.0, 0
    p, yv = prediksi(va_ids, va_y)
    pred = p.argmax(1)
    acc = accuracy_score(yv, pred)
    f1 = precision_recall_fscore_support(yv, pred, average="macro")[2]
    vloss = float(-np.mean(np.log(p[np.arange(len(yv)), yv] + 1e-9)))
    riwayat["epoch"].append(ep); riwayat["val_acc"].append(acc)
    riwayat["val_f1"].append(f1); riwayat["val_loss"].append(vloss)
    print(f"== epoch {ep}: val_acc {acc:.4f} val_f1 {f1:.4f} val_loss {vloss:.4f}", flush=True)
    if f1 > best_f1:
        best_f1 = f1
        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)
        print("   model terbaik disimpan", flush=True)

durasi = (time.time() - t0) / 60

# ------------------------- 4. evaluasi di test set -------------------------
model = BertForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
p, yt = prediksi(te_ids, te_y)
pred = p.argmax(1)
acc = accuracy_score(yt, pred)
prec, rec, f1, _ = precision_recall_fscore_support(yt, pred, average="macro")
cm = confusion_matrix(yt, pred)
report = classification_report(yt, pred, target_names=["negatif", "positif"], digits=4)
print(report)

metrik = {
    "model": "Transformer (BERT, 4 layer) — dilatih dari nol pada ulasan Vidio",
    "parameter": n_param, "vocab": tokenizer.vocab_size, "max_len": MAX_LEN,
    "epoch": EPOCHS, "batch": BATCH, "learning_rate": LR,
    "durasi_training_menit": round(durasi, 1),
    "data": {"train": len(tr_ids), "val": len(va_ids), "test": len(te_ids)},
    "test": {"accuracy": acc, "precision_macro": prec, "recall_macro": rec, "f1_macro": f1,
             "confusion_matrix": {"label": ["negatif", "positif"], "matrix": cm.tolist()}},
    "riwayat": riwayat,
}
with open(os.path.join(HASIL, "metrik_test.json"), "w", encoding="utf-8") as f:
    json.dump(metrik, f, ensure_ascii=False, indent=2)
with open(os.path.join(HASIL, "classification_report.txt"), "w", encoding="utf-8") as f:
    f.write(report)

info = {
    "nama": "Transformer BERT-mini (dilatih dari nol)",
    "arsitektur": "BertForSequenceClassification, 4 layer, hidden 256, 4 head",
    "dataset": "Ulasan aplikasi Vidio (bintang 1 = negatif, bintang 5 = positif), seimbang",
    "akurasi_test": round(acc, 4), "f1_test": round(f1, 4),
    "dibuat": datetime.now().strftime("%Y-%m-%d"),
}
with open(os.path.join(MODEL_DIR, "info_model.json"), "w", encoding="utf-8") as f:
    json.dump(info, f, ensure_ascii=False, indent=2)

# ------------------------------ 5. grafik ------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(4.6, 4))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "#1f2937", fontsize=13)
ax.set_xticks([0, 1], ["negatif", "positif"]); ax.set_yticks([0, 1], ["negatif", "positif"])
ax.set_xlabel("Prediksi"); ax.set_ylabel("Label asli")
ax.set_title(f"Confusion Matrix (test)\nakurasi {acc:.2%}")
fig.tight_layout(); fig.savefig(os.path.join(HASIL, "confusion_matrix.png"), dpi=150); plt.close(fig)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
a1.plot(riwayat["step"], riwayat["train_loss"], color="#2563eb")
a1.set_title("Train loss"); a1.set_xlabel("step"); a1.grid(alpha=.3)
a2.plot(riwayat["epoch"], riwayat["val_acc"], marker="o", color="#16a34a", label="val accuracy")
a2.plot(riwayat["epoch"], riwayat["val_f1"], marker="s", color="#9333ea", label="val F1")
a2.set_title("Validasi per epoch"); a2.set_xlabel("epoch"); a2.set_xticks(riwayat["epoch"])
a2.legend(); a2.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(HASIL, "kurva_training.png"), dpi=150); plt.close(fig)
print(f"Selesai. Akurasi test {acc:.4f}, F1 {f1:.4f}, durasi {durasi:.1f} menit")
