# 🗺️ ROADMAP — Trendyol Arama Alaka Düzeyi Yarışması 2026

> **Son Güncelleme:** 26 Haziran 2026  
> **Durum:** 🟢 Aktif  
> **Kalan Süre:** ~21 gün (Deadline: 17 Temmuz 2026)

---

## 📌 Genel Strateji

Bu yarışmada temel zorluk şudur: **Eğitim verisi yalnızca pozitif çiftler içeriyor**, ancak test seti hem pozitif hem negatif çiftler içeriyor. Bu yüzden modelimizin iki kritik bileşeni olacak:

1. **Negatif Örnek Üretimi** — Modelin "alakasız" çiftleri tanıyabilmesi için sentetik negatif örnekler oluşturmak
2. **Semantik Benzerlik Modeli** — Arama terimi ile ürün arasındaki alaka düzeyini ölçmek

---

## 🚦 Aşamalar

### ✅ Aşama 0 — Hazırlık & Ortam Kurulumu
> Hedef: Çalışma ortamını hazırlamak, veriyi anlamak

- [ ] Git repo yapısını oluştur (`notebooks/`, `src/`, `submissions/` vb.)
- [ ] `requirements.txt` oluştur
- [ ] `.gitignore` oluştur (data klasörünü hariç tut)
- [ ] Takım üyelerine görev dağılımı yap

---

### 🔍 Aşama 1 — Keşifçi Veri Analizi (EDA)
> Hedef: Veriyi derinlemesine anlamak, veri kalitesini değerlendirmek  
> Sorumlu: —  
> Klasör: `notebooks/01_eda/`

**Yapılacaklar:**
- [ ] `items.csv` analizi
  - [ ] Kategori dağılımı (kaç seviye var? En yaygın kategoriler?)
  - [ ] `gender` ve `age_group` boş değer analizi (~61% unknown!)
  - [ ] `attributes` kolonunun parse edilmesi ve içeriğinin incelenmesi
  - [ ] Ürün başlığı uzunluk dağılımı
  - [ ] Marka dağılımı (79.791 unique brand var)
- [ ] `terms.csv` analizi
  - [ ] Arama terimi uzunluk dağılımı
  - [ ] En sık geçen terimler
  - [ ] Türkçe dil özellikleri
- [ ] `training_pairs.csv` analizi
  - [ ] Kaç unique term ve item var?
  - [ ] Bir terimin kaç ürünle eşleştiği
  - [ ] Bir ürünün kaç termle eşleştiği
- [ ] `submission_pairs.csv` analizi
  - [ ] Train ile overlap var mı?
  - [ ] Kaç unique term ve item var?

**Kritik Sorular:**
- [ ] `attributes` kolonundaki veri ne kadar zengin ve tutarlı?
- [ ] Kategoriler arama terimleriyle ne kadar örtüşüyor?
- [ ] Negatif çiftlerin eğitimde nasıl oluşturulacağına dair ilk içgörüler neler?

---

### ⚗️ Aşama 2 — Negatif Örnek Üretimi
> Hedef: Kaliteli negatif örnekler üretmek (en kritik aşama!)  
> Sorumlu: —  
> Klasör: `notebooks/02_negative_sampling/`

**Stratejiler (sırayla denenecek):**

#### 2.1 — Random Negative Sampling (Baseline)
- [ ] Her pozitif çift için rastgele bir ürün seç (farklı kategoriden)
- [ ] 1:1 veya 1:5 pozitif:negatif oranını dene

#### 2.2 — Hard Negative Sampling
- [ ] Aynı kategoriden ama farklı ürün seç (daha zor negatifler)
- [ ] BM25 ile en benzer ama alakasız ürünleri bul

#### 2.3 — In-Batch Negatives
- [ ] Batch içindeki diğer çiftlerin ürünlerini negatif olarak kullan
- [ ] Özellikle embedding tabanlı modeller için etkili

#### 2.4 — Semantic Hard Negatives
- [ ] Embedding modeli ile benzer ama eşleşmeyen çiftleri bul
- [ ] Iterative olarak güçlendirilebilir

---

### 🛠️ Aşama 3 — Özellik Mühendisliği
> Hedef: Anlamlı özellikler çıkarmak  
> Sorumlu: —  
> Klasör: `notebooks/03_feature_engineering/`

**Text Özellikleri:**
- [ ] Query ↔ Title token overlap oranı
- [ ] Query ↔ Category overlap oranı
- [ ] Query ↔ Brand eşleşmesi
- [ ] Query ↔ Attributes overlap oranı
- [ ] BM25 benzerlik skoru

**Semantik Özellikler:**
- [ ] Türkçe BERT modeli ile embedding benzerliği
  - [ ] `dbmdz/bert-base-turkish-cased`
  - [ ] `savasy/bert-base-turkish-sentiment-cased`
- [ ] Cross-encoder tabanlı skor

**Yapısal Özellikler:**
- [ ] Kategori derinliği
- [ ] Ürün başlığı uzunluğu
- [ ] Attribute sayısı

---

### 🤖 Aşama 4 — Modelleme
> Hedef: Güçlü bir model geliştirmek  
> Sorumlu: —  
> Klasör: `notebooks/04_modeling/`

#### 4.1 — Baseline Modeller (Hızlı Başlangıç)
- [ ] TF-IDF + Logistic Regression
- [ ] TF-IDF + LightGBM
- [ ] BM25 tabanlı sıralama → binary threshold

#### 4.2 — Bi-Encoder Modeller (Embedding)
- [ ] Sentence-BERT fine-tuning (MultipleNegativesRankingLoss)
- [ ] Türkçe destekli model seçimi:
  - `sentence-transformers/paraphrase-multilingual-mpnet-base-v2`
  - `intfloat/multilingual-e5-large`
  - Türkçe fine-tuned BERT

#### 4.3 — Cross-Encoder Modeller (Reranking)
- [ ] Cross-encoder fine-tuning (daha yavaş ama genellikle daha iyi)
- [ ] Bi-encoder → cross-encoder pipeline

#### 4.4 — LLM Tabanlı Yaklaşımlar (Opsiyonel)
- [ ] Prompt-based sınıflandırma (zero-shot)
- [ ] Few-shot ile ince ayar

---

### 🔗 Aşama 5 — Ensemble & Optimizasyon
> Hedef: Modelleri birleştirerek skoru artırmak  
> Sorumlu: —  
> Klasör: `notebooks/05_ensemble/`

- [ ] Farklı modellerin prediction'larını blend et (weighted average)
- [ ] Threshold optimizasyonu (F1 için optimal threshold bul)
- [ ] Stacking dene
- [ ] Post-processing: kategori bazlı rule-based düzeltmeler

---

### 🎯 Aşama 6 — Hackathon Hazırlığı
> Hedef: Fiziksel hackathon için hazır olmak

- [ ] Modeli API olarak servisleştir (FastAPI / Flask)
- [ ] Model açıklanabilirlik arayüzü (SHAP, LIME veya custom)
- [ ] Model hız optimizasyonu (inference time azalt)
- [ ] Final raporu yaz
- [ ] Sunum hazırla

---

## 📊 Deney Takibi

| Tarih | Deney | Yaklaşım | Val F1 | Public LB | Notlar |
|-------|-------|----------|--------|-----------|--------|
| — | EXP-001 | Baseline TF-IDF | — | — | — |

---

## 🧠 Önemli Notlar & İçgörüler

### Yarışma Özgün Zorlukları
1. **Yalnızca pozitif eğitim verisi** → Negatif örnekleme kritik
2. **Anonimleştirilmiş ID'ler** → Hash'ler içerik bilgisi taşımıyor, sadece metin alanlarına güvenilecek
3. **Çok geniş ürün yelpazesi** → 919K+ ürün, 79K+ marka
4. **Türkçe dil** → Türkçe destekli modeller önceliklendirilmeli
5. **%61 unknown gender** → Bu kolonun kullanımını dikkatli değerlendirmeli

### Metrik Hakkında
- Macro F1 her iki sınıfı eşit ağırlıklandırıyor
- Hem precision hem recall dengelemek gerekiyor
- Threshold optimizasyonu önemli

### Kaggle Kısıtları
- GPU sınırlaması → Büyük modellerde dikkatli olunmalı
- Submission başına limiti takip et

---

## 🔗 Yararlı Kaynaklar

- [Kaggle Yarışma Sayfası](https://www.kaggle.com/)
- [Sentence Transformers Dökümantasyonu](https://www.sbert.net/)
- [Hugging Face — Türkçe Modeller](https://huggingface.co/models?language=tr)
- [BM25 Python Kütüphanesi](https://github.com/dorianbrown/rank_bm25)
- [LightGBM](https://lightgbm.readthedocs.io/)

---

## 🗓️ Haftalık Sprint Planı

### Hafta 1 (26 Haz – 2 Tem)
- EDA tamamla
- Negatif örnekleme stratejilerini belirle
- İlk baseline modeli çalıştır ve Kaggle'a gönder

### Hafta 2 (3 – 10 Tem)
- Bi-encoder modeli geliştir ve fine-tune et
- Özellik mühendisliğini tamamla
- Ensemble denemeleri başlat

### Hafta 3 (11 – 17 Tem) — Final Sprint
- En iyi modeli optimize et
- Threshold ayarı
- Son submission (deadline: 17 Temmuz)
