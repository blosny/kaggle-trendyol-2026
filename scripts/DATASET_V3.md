# Veri Seti v3 — Kullanım Kılavuzu

## Üretilen dosyalar (`data/processed/`)

| Dosya | Açıklama |
|---|---|
| `train_v3_perfect.csv` | Eğitim: binary 0/1, oran 1:3, term-disjoint train split |
| `val_test_1_15_v2.csv` | Validation: oran 1:15, **sıfır term sızıntısı** |
| `term_split_v3.json` | Hangi `term_id`'ler train / val |
| `dataset_audit_v3.json` | Leakage + kalite metrikleri |

## v2 → v3 farkları

- **Sızıntı giderildi:** Eski `val_test_1_15` train ile %84.9 term overlap içeriyordu; v2'de **0 overlap**.
- **False-negative temizliği:** query⊂product, yüksek token overlap, hard-katman kuralları.
- **Binary label:** BCE / Cross-Encoder ile doğrudan uyumlu.
- **Negatif karışımı:** Sorgu başına mümkünse ~%35 hard + easy pad.

## Pipeline

```bash
# 1) Veri setini (yeniden) üret
python scripts/build_perfect_dataset_v3.py

# 2) Cross-Encoder eğit (Colab veya GPU makine)
python notebooks/04_hard_negative_mining/train_cross_encoder.py

# 3) Eşik tara (0.30–0.90, macro-F1)
python scripts/optimize_threshold_v3.py --model-path models/cross-encoder-v3

# 4) Submission (eşik ile)
python notebooks/04_hard_negative_mining/apply_threshold_cross_encoder.py
```

## Colab / Drive

Drive'a şu dosyaları kopyala:
- `data/processed/train_v3_perfect.csv`
- `data/processed/val_test_1_15_v2.csv`
- `data/processed/term_split_v3.json`

## 0.93 F1 hedefi hakkında

Macro-F1'de 0.93 için:
1. **Temiz val** (v2) üzerinde eşik optimizasyonu şart — 50/50 val ile eşik **yanılır**.
2. Cross-Encoder + yeterli epoch (1 epoch başlangıç; gerekirse 2–3).
3. Eşiği `val_test_1_15_v2` üzerinde 0.01 adımla tara.
4. Kaggle LB ile local val farkını izle; term-disjoint val LB'ye daha yakın olmalı.

Veri tarafında kalan risk: `residual_fn_suspect` (audit dosyasında) — çok düşük ama sıfır değil. İkinci tur CE-denoise ile daha da düşürülebilir.
