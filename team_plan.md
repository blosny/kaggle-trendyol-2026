# Trendyol E-Ticaret Yarışması 2026 - Takım Görev Dağılımı ve Planı

Bu belge, takımdaki her bir üyenin sorumlu olduğu görevleri ve GitHub'daki (Issues) karşılıklarını listelemektedir.

## 📌 Görev Dağılımı (10 Temmuz'a Kadar)

### 1. [DATA-QA] Feleknaz: Ortak Validation Seti Tasarımı ve Deney Takip Tablosu (#10)
**Atanan Kişi:** @Feleknazsnl  
**İlgili Klasör:** `notebooks/01_eda_and_validation/`  
**Hedef:** Herkes farklı modeller eğitirken takımı aynı hedefte tutmak, veri kalitesini korumak ve skorları merkezi bir yerde raporlamak.
- [ ] Tüm ekibin lokalde aynı verilerle test yapabilmesi için adil bir Ortak Validation (Doğrulama) Seti ayrılmasına öncülük etmek.
- [ ] Ekip üyelerinin ürettiği negatif örneklerin mantıksal doğruluğunu el yordamıyla kontrol etmek (Data Sanity Check).
- [ ] `roadmap.md` içerisindeki "Submission Geçmişi" tablosunu güncel tutarak kimin, hangi parametreyle, ne skor aldığını tek bir merkezde toplamak.

### 2. [MODEL-EĞİTİMİ] Rümeysa: Veri Zenginleştirme, BM25 ve Alternatif Negatif Örneklemeler (#9)
**Atanan Kişi:** @Rmueysa  
**İlgili Klasör:** `notebooks/02_data_augmentation_and_sampling/`  
**Hedef:** `items.csv` içindeki ham verileri zenginleştirerek ve farklı negatif örnekleme oranlarını test ederek model başarılarını yukarı taşımak.
- [ ] Ürünlerin kategori, cinsiyet, marka ve attributes alanlarını temizleyip ürün başlığına ekleyerek metni zenginleştirmek (Data Augmentation).
- [ ] Farklı negatif örnekleme oranlarının (1:1, 1:3, 1:5) model skorlarına etkisini test etmek.
- [ ] TF-IDF ve BM25 gibi geleneksel arama motoru algoritmalarının bu verideki baseline gücünü denemek.

### 3. [MODEL-EĞİTİMİ] Beşir: Özellik Mühendisliği + LightGBM / XGBoost Dünyası (#8)
**Atanan Kişi:** @mbesirkesen  
**İlgili Klasör:** `notebooks/03_feature_engineering/`  
**Hedef:** Metinleri sadece derin öğrenmeye bırakmayıp, güçlü tablosal özellikler (Feature Engineering) üreterek hızlı ve kararlı ağaç tabanlı modeller geliştirmek.
- [ ] Kelime benzerlikleri, Jaccard skoru, karakter/kelime uzunlukları, marka ve kategori eşleşmesi gibi metinsel özellikler üretmek.
- [ ] Bu özellikleri `src/features/` altında fonksiyonlaştırmak.
- [ ] Üretilen özelliklerle LightGBM veya XGBoost modellerini eğitip Lokal Macro F1 skorunu kaydetmek.

### 4. [MODEL-EĞİTİMİ] Taha: Bi-Encoder + Hard Negative Mining Model Deneyleri (#6)
**Atanan Kişi:** @blosny  
**İlgili Klasör:** `notebooks/04_bi_encoder/`  
**Hedef:** Sentence Transformers veya benzeri bir kütüphaneyle derin öğrenme tabanlı bir Bi-Encoder mimarisi kurmak ve geliştirmek.
- [ ] `src/data/loader.py` üzerinden temel veri yükleme altyapısını kurmak.
- [ ] Başlangıç için rastgele negatif örneklerle bir baseline Bi-Encoder eğitmek.
- [ ] Modelin en çok zorlandığı yanlışları (false positives) tespit edip Hard Negative Mining yöntemine geçiş yapmak.
- [ ] Lokal Macro F1 skorunu ve üretilen test tahminlerini kaydetmek.

### 5. [MODEL-EĞİTİMİ] Leyla: Cross-Encoder (mDeBERTa) ve Reranking Deneyleri (#7)
**Atanan Kişi:** @leylaerdgn  
**İlgili Klasör:** `notebooks/05_cross_encoder/`  
**Hedef:** Arama terimi ile ürün başlığını doğrudan yan yana koyup aralarındaki ilişkiyi yüksek isabetle puanlayan bir Cross-Encoder modeli eğitmek.
- [ ] mDeBERTa-v3-base veya benzeri açık kaynaklı modellerle Cross-Encoder notebook'unu ayağa kaldırmak.
- [ ] Bi-Encoder çıktılarını alıp yeniden sıralayacak (Rerank) bir test akışı kurgulamak.
- [ ] Model hızı ve çıkarım (inference) sürelerini optimize ederek en iyi Lokal Macro F1 skorunu yakalamak.
