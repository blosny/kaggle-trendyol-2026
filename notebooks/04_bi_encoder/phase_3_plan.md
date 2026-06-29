# Kaggle Trendyol 2026 - Phase 3 (Zirveye Çıkış Planı)

Bu dosya, takım kaptanı Taha'nın Kaggle'da 0.90+ barajını aşması için hazırlanmış olan yerel (Local CV) stratejisinin adımlarını içermektedir.

## Strateji Özeti: "Trust your Local CV"
Kaggle submission (teslim) haklarımız çok değerli (Günde 1 kez). Bu yüzden Kaggle'a körü körüne dosya yollamak yerine, Kaggle test setinin "ikizini" kendi bilgisayarımızda (Colab'da) oluşturacağız. F1 skorumuz Colab'da 0.88-0.90 bandını geçene kadar kendi içimizde yarışacak, sadece emin olduğumuzda Kaggle'a yükleyeceğiz.

## Uygulama Adımları (Pipeline)

Bu klasördeki (`04_bi_encoder`) dosyalar çalışma sırasına (1'den 6'ya) göre numaralandırılmıştır:

1. **`1_create_local_cv_split.py` (Local CV için ayrım)**
   - Mevcut validation ayrımımız sadece "Kolay Negatiflerden" oluşuyordu.
   - **Yarınki Görev:** Veriyi Train/Validation olarak bölerken, Validation setine de "Zorlu Negatifleri (Hard Negatives)" dahil ederek Kaggle sınavının ikizini yaratacağız.

2. **`2_generate_dense_hard_negatives.py` (Zorlu çeldirici üretimi)**
   - Bi-Encoder ile zorlu çeldiriciler üretiyoruz. Phase 2.5'te bu adımı 1:1 dengeli (Balanced) olacak şekilde mükemmelleştirdik.

3. **`3_train_cross_encoder.py` (Model eğitimi)**
   - Literatür araştırmasının en büyük bulgusu: Trendyol'un bizzat yayınladığı `Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0` modelini kullanmalıyız!
   - **Yarınki Görev:** Eğitim altyapımızı genel geçer bir BERT yerine, doğrudan bu e-ticaret (domain-specific) modeline entegre edeceğiz.

4. **`4_optimize_threshold_for_f1.py` (Eşik bulma)**
   - Eğittiğimiz modelin (TY-ecomm-embed) en iyi F1'i verdiği `THRESHOLD` (Eşik) değerini, 1. Adımda oluşturduğumuz "Kaggle İkizi" zorlu Validation seti üzerinde bulacağız.

5. **`5_infer_cross_encoder_for_submission.py` (Sınav çözümü)**
   - Bulduğumuz en iyi eşik değeriyle, 3.3 milyonluk asıl test verisini (Inference) çözeceğiz.

6. **`6_train_xgboost_ensemble_model.py` (Melez model - Son Vuruş)**
   - Literatür diyor ki: "Sadece Derin Öğrenme yetmez!"
   - **Yarınki Görev:** Jaccard benzerliği (kelime kesişimi), arama uzunlukları ve Derin Öğrenme skorumuzu bir Ağaç Algoritmasına (XGBoost/LightGBM) verip hepsini harmanlayacağız (Ensemble). Asıl 0.92 rekoru buradan gelecek.
