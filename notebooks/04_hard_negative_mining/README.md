# 🚀 Bootstrap & Multi-Round Hard Negative Mining Pipeline

Bu klasör, Trendyol E-Ticaret Arama Alaka Düzeyi Yarışması için geliştirilen sızıntısız veri bölme, çok aşamalı statik/dinamik negatif madenciliği, Bi-Encoder & Cross-Encoder eğitim ve çıkarım (inference) hattını içerir.

---

## 📋 Pipeline Çalışma Sırası ve Dosya Kılavuzu

### 1. Veri Hazırlama ve Ön İşleme Aşamaları
*   **`split_query_grouped_data.py`**
    *   *Görevi:* Orijinal 250k pozitif çifti arama sorgularına (`term_id`) göre gruplayarak sızıntısız (zero query leakage) şekilde %85 Train, %10 Dev, %5 Test olarak böler.
*   **`freeze_product_text.py`**
    *   *Görevi:* Ürün detaylarındaki %61 eksik yaş ve cinsiyet verilerini başlık/kategori kelimelerinden kurtarır. Marka, başlık, kategori ve öznitelikleri dondurulmuş (frozen) standart bir metin yapısına (`items_preprocessed.csv`) getirir.

### 2. Isınma (Bootstrap) Modeli Eğitimi
*   **`train_bootstrap_model.py`**
    *   *Görevi:* Sadece pozitif çiftleri ve In-Batch negatifleri kullanarak E5 modelini 1 epoch eğitir (Round 0). Bu model sonraki aşamalarda çeldiricileri filtrelemek (denoising) için kullanılır.

### 3. Statik Negatif Madenciliği ve Round 1 Eğitimi
*   **`mine_static_negatives.py`**
    *   *Görevi:* Rastgele Kolay (L1), Yapısal Zıtlık (L2) ve TF-IDF Hard (L3) negatifleri üretir. Isınma modeliyle kosinüs benzerliği > 0.85 olan gizli pozitifleri ayıklar (denoising).
*   **`train_round1_model.py`**
    *   *Görevi:* 1.44M satırlık statik negatif içeren veri setinde E5 modelini eğitir.

### 4. Dinamik Negatif Madenciliği ve Kusursuz Oran Setlerinin Üretimi
*   **`mine_dynamic_negatives.py`**
    *   *Görevi:* Round 1 modelinin temsil uzayında **FAISS GPU Batch Search** kullanarak en zor semantik çeldiricileri avlar.
*   **`generate_perfect_ratio_datasets.py`**
    *   *Görevi:* Statik ve dinamik negatif havuzlarını birleştirir. Sorgu bazında mükerrer kayıtları ve zehirli çiftleri temizler. Her sorgu için en zor negatiften başlayarak tam 1:1, 1:2 ve 1:3 oranlarında **sıfır mükerrerlikli ve dengeli** nihai eğitim setlerini üretir.

### 5. Bi-Encoder Eğitim, Değerlendirme ve Tahmin
*   **`train_ratio_model.py`**
    *   *Görevi:* Üretilen oran setlerinde (örn: 1:3) E5 Bi-Encoder modelini eğitir.
*   **`evaluate_model.py`**
    *   *Görevi:* Eğitilen Bi-Encoder modellerini Recall@K ve MRR@10 metrikleriyle doğrular.
*   **`optimize_threshold.py`**
    *   *Görevi:* `val_split.csv` doğrulama setinde F1 skorunu en yüksek yapan benzerlik eşik değerini bulur.
*   **`infer_bi_encoder.py`**
    *   *Görevi:* 3.3 Milyonluk Kaggle test setini Bi-Encoder ile hızlıca puanlar.

### 6. Cross-Encoder Eğitim, Değerlendirme ve Tahmin (Reranker)
*   **`train_cross_encoder.py`**
    *   *Görevi:* Türkçe BERT modelini, 1:3 oranlı kaliteli veri setimizle Cross-Encoder olarak eğitir.
*   **`evaluate_cross_encoder.py`**
    *   *Görevi:* Cross-Encoder için eşik değerini arar. Test setinin dengesizliğini simüle etmek için doğrulama setini **1:15 (1 pozitif / 15 negatif)** oranında örnekleyerek gerçekçi optimal eşiği (örn: 0.80) bulur.
*   **`infer_cross_encoder_fast.py`**
    *   *Görevi:* 3.3 Milyonluk test setini paralel tokenization ve dinamik padding ile A100 GPU'da ultra hızlı puanlar ve ham skorları (`cross_encoder_raw_scores.csv`) Drive'a kaydeder.
*   **`apply_threshold_cross_encoder.py`**
    *   *Görevi:* Kaydedilen ham skorlara istenen eşik değerini uygulayarak **2 saniye içinde** yeni bir Kaggle submission dosyası yazar (Modeli tekrar çalıştırmaz).
