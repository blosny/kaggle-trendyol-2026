# 📋 Submission Geçmişi

| Tarih | Dosya Adı | Public Score | Model | Veri | Eşik | Not |
|-------|-----------|-------------|-------|------|------|-----|
| 09.07 | `submission_transformer.csv` | 0.646 | BERTurk-base (110M) | %15 (152K satır) | 0.35 | İlk cross-encoder denemesi |
| 09.07 | `submission_cross_encoder_optimized.csv` | 0.672 | — | — | — | Önceki en iyi skor |
| 10.07 | `submission_r_e5_large.csv` | **0.683** | e5-large (560M) | %100 (1M satır) | 0.50 | Trainer API — **En iyi skor** |
| 10.07 | `submission_e5_large_final.csv` | 0.647 | e5-large (560M) | %100 (1M satır) | 0.25 | Custom PyTorch Loop |
| — | `submission_top1_per_query (1).csv` | 0.264 | — | — | — | Muhammed'in denemesi |
| — | `submission_rank625.csv` | 0.481 | BERTurk-base (110M) | — | — | 1 epoch denemesi |
