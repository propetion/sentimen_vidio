/*
 * Mesin inferensi Transformer (BERT) murni JavaScript — tanpa library.
 * Memuat bobot model_web.txt (base64) + vocab.json hasil training/ekspor_model_web.py,
 * lalu menjalankan: preprocessing -> tokenisasi WordPiece -> 4 layer
 * Transformer encoder (self-attention) -> pooler -> classifier -> softmax.
 * Dipakai oleh index.html (browser) dan bisa diuji dengan Node.js.
 */
(function (global) {
  "use strict";

  // ---------- 1. preprocessing (sama dengan preprocessing.py) ----------
  function bersihkanTeks(teks) {
    let t = String(teks == null ? "" : teks).toLowerCase();
    t = t.replace(/https?:\/\/\S+|www\.\S+/g, " ");
    t = t.replace(/@[\p{L}\p{N}_]+/gu, " ");
    t = t.replace(/[^a-z0-9\s.,!?']/g, " ");
    t = t.replace(/([a-z])\1{2,}/g, "$1");
    t = t.replace(/([.,!?'])\1+/g, "$1");
    return t.replace(/\s+/g, " ").trim();
  }
  function teksValid(t) { return t.length >= 2 && /[a-z]/.test(t); }

  // ---------- 2. tokenizer WordPiece ----------
  function buatTokenizer(vocab) {
    const id = new Map(vocab.map((t, i) => [t, i]));
    const UNK = id.get("[UNK]"), CLS = id.get("[CLS]"), SEP = id.get("[SEP]");
    function wordpiece(kata) {
      if (kata.length > 100) return [UNK];
      const out = [];
      let mulai = 0;
      while (mulai < kata.length) {
        let akhir = kata.length, cocok = -1;
        while (mulai < akhir) {
          const sub = (mulai > 0 ? "##" : "") + kata.slice(mulai, akhir);
          if (id.has(sub)) { cocok = id.get(sub); break; }
          akhir--;
        }
        if (cocok < 0) return [UNK];
        out.push(cocok);
        mulai = akhir;
      }
      return out;
    }
    return function encode(teks, maxLen) {
      const kata = teks.match(/[a-z0-9]+|[^\sa-z0-9]/g) || [];
      let ids = [];
      for (const k of kata) ids = ids.concat(wordpiece(k));
      ids = ids.slice(0, maxLen - 2);
      return { ids: [CLS, ...ids, SEP], token: kata };
    };
  }

  // ---------- 3. muat bobot ----------
  function bacaModel(buffer) {
    const dv = new DataView(buffer);
    const hLen = dv.getUint32(0, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, hLen)));
    const base = 4 + hLen;
    const T = {};
    for (const t of header.tensors) {
      const n = t.shape.reduce((a, b) => a * b, 1);
      T[t.nama] = t.dtype === "int8"
        ? new Int8Array(buffer, base + t.offset, n)
        : new Float32Array(buffer.slice(base + t.offset, base + t.offset + n * 4));
    }
    return { cfg: header.config, T };
  }

  // ---------- 4. operasi dasar ----------
  // y[L, out] = x[L, in] · Wᵀ + b, W int8 per baris dengan skala
  function linear(x, L, din, W, nama) {
    const q = W[nama + ".weight#q"], s = W[nama + ".weight#s"], b = W[nama + ".bias"];
    const dout = s.length, y = new Float32Array(L * dout);
    for (let l = 0; l < L; l++) {
      const xo = l * din, yo = l * dout;
      for (let o = 0; o < dout; o++) {
        let acc = 0;
        const ro = o * din;
        for (let i = 0; i < din; i++) acc += q[ro + i] * x[xo + i];
        y[yo + o] = acc * s[o] + b[o];
      }
    }
    return y;
  }
  function layerNorm(x, L, d, g, b, eps) {
    for (let l = 0; l < L; l++) {
      const o = l * d;
      let m = 0, v = 0;
      for (let i = 0; i < d; i++) m += x[o + i];
      m /= d;
      for (let i = 0; i < d; i++) { const z = x[o + i] - m; v += z * z; }
      const inv = 1 / Math.sqrt(v / d + eps);
      for (let i = 0; i < d; i++) x[o + i] = (x[o + i] - m) * inv * g[i] + b[i];
    }
    return x;
  }
  function erf(x) { // Abramowitz-Stegun 7.1.26
    const s = Math.sign(x); x = Math.abs(x);
    const t = 1 / (1 + 0.3275911 * x);
    const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
    return s * y;
  }
  const gelu = x => 0.5 * x * (1 + erf(x / Math.SQRT2));

  // ---------- 5. forward pass BERT ----------
  function forward(model, ids) {
    const { cfg, T } = model, d = cfg.hidden, H = cfg.heads, dh = d / H, L = ids.length;
    const P = "bert.";
    // embedding: kata + posisi + token_type(0)
    const x = new Float32Array(L * d);
    const qE = T[P + "embeddings.word_embeddings.weight#q"], sE = T[P + "embeddings.word_embeddings.weight#s"];
    const pE = T[P + "embeddings.position_embeddings.weight#q"], spE = T[P + "embeddings.position_embeddings.weight#s"];
    const tE = T[P + "embeddings.token_type_embeddings.weight"];
    for (let l = 0; l < L; l++) for (let i = 0; i < d; i++)
      x[l * d + i] = qE[ids[l] * d + i] * sE[ids[l]] + pE[l * d + i] * spE[l] + tE[i];
    layerNorm(x, L, d, T[P + "embeddings.LayerNorm.weight"], T[P + "embeddings.LayerNorm.bias"], cfg.eps);

    let h = x;
    for (let k = 0; k < cfg.layers; k++) {
      const pre = `${P}encoder.layer.${k}.`;
      const Q = linear(h, L, d, T, pre + "attention.self.query");
      const K = linear(h, L, d, T, pre + "attention.self.key");
      const V = linear(h, L, d, T, pre + "attention.self.value");
      const ctx = new Float32Array(L * d), sc = new Float32Array(L), skala = 1 / Math.sqrt(dh);
      for (let hd = 0; hd < H; hd++) {
        const off = hd * dh;
        for (let i = 0; i < L; i++) {
          let mx = -Infinity;
          for (let j = 0; j < L; j++) {
            let a = 0;
            for (let e = 0; e < dh; e++) a += Q[i * d + off + e] * K[j * d + off + e];
            sc[j] = a * skala; if (sc[j] > mx) mx = sc[j];
          }
          let sum = 0;
          for (let j = 0; j < L; j++) { sc[j] = Math.exp(sc[j] - mx); sum += sc[j]; }
          for (let j = 0; j < L; j++) {
            const w = sc[j] / sum;
            for (let e = 0; e < dh; e++) ctx[i * d + off + e] += w * V[j * d + off + e];
          }
        }
      }
      const att = linear(ctx, L, d, T, pre + "attention.output.dense");
      for (let i = 0; i < att.length; i++) att[i] += h[i];
      layerNorm(att, L, d, T[pre + "attention.output.LayerNorm.weight"], T[pre + "attention.output.LayerNorm.bias"], cfg.eps);
      const mid = linear(att, L, d, T, pre + "intermediate.dense");
      for (let i = 0; i < mid.length; i++) mid[i] = gelu(mid[i]);
      const out = linear(mid, L, cfg.intermediate, T, pre + "output.dense");
      for (let i = 0; i < out.length; i++) out[i] += att[i];
      layerNorm(out, L, d, T[pre + "output.LayerNorm.weight"], T[pre + "output.LayerNorm.bias"], cfg.eps);
      h = out;
    }
    const pooled = linear(h.subarray(0, d), 1, d, T, P + "pooler.dense").map(Math.tanh);
    const logits = linear(pooled, 1, d, T, "classifier");
    const mx = Math.max(...logits), ex = Array.from(logits, v => Math.exp(v - mx)), s = ex.reduce((a, b) => a + b, 0);
    return ex.map(v => v / s);
  }

  function buatPrediktor(buffer, vocab) {
    const model = bacaModel(buffer), encode = buatTokenizer(vocab), lab = model.cfg.id2label;
    return function prediksi(teks) {
      const bersih = bersihkanTeks(teks);
      if (!teksValid(bersih)) return { error: "Teks tidak bisa dianalisis. Tulis ulasan dengan huruf (bukan hanya emoji/simbol)." };
      const { ids } = encode(bersih, model.cfg.max_len);
      const p = forward(model, ids);
      const idx = p[1] > p[0] ? 1 : 0;
      const probabilitas = {};
      p.forEach((v, i) => { probabilitas[lab[i]] = v * 100; });
      return { teks_bersih: bersih, label: lab[idx], keyakinan: p[idx] * 100, probabilitas, jumlah_token: ids.length };
    };
  }

  const api = { bersihkanTeks, teksValid, buatPrediktor };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else global.Sentimen = api;
})(typeof window !== "undefined" ? window : globalThis);
