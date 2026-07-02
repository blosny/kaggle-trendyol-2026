# İki Aşamalı (Multi-Round) Negatif Örnekleme ve Bootstrap Modelleme Planı

Bu plan, eğitim veri setinde bulunmayan negatif etiketleri (label=0) en yüksek kalitede üretmek ve model eğitiminin gürültülü etiketlere karşı dayanıklılığını artırmak amacıyla arkadaşınızın sunduğu **Nihai Spesifikasyon (Bölüm A & B)** temel alınarak hazırlanmıştır.

Stratejimizin en kritik yeniliği, negatif madenciliğini **tek geçişte değil, iki aşamada (Round 0, 1 ve 2)** yapmaktır. Bu sayede, "henüz eğitilmemiş modeli kullanarak o modele zor negatif bulma" çelişkisini (döngüsellik) tamamen aşmış olacağız.

---

## User Review Required

> [!IMPORTANT]
> **Dosya Organizasyonu**
> Tüm bu temiz, iki aşamalı akışı diğer takım arkadaşlarımızın (Beşir ve Leyla) çalışmalarından tamamen izole etmek ve düzeni korumak amacıyla `notebooks/04_bi_encoder/` klasörü altında yeni bir alt klasör oluşturacağız:
> **[notebooks/04_bi_encoder/bootstrap_and_multi_round/](file:///c:/projects/kaggle-trendyol-e-ticaret-yar%C4%B1%C5%9Fmas%C4%B1-2026/notebooks/04_bi_encoder/bootstrap_and_multi_round/)**

> [!WARNING]
> **Adım 3 (Round 0) Bootstrap Eğitimi**
> `intfloat/multilingual-e5-base` modelini **yalnızca orijinal 250k pozitif çiftle** ve **In-Batch Negatives** (batch içindeki diğer pozitifleri negatif sayma) tekniğiyle contrastive loss kullanarak eğiteceğiz. Bu model hiçbir sentetik negatif görmeyeceği için döngüsellik riski taşımayacaktır. Sadece Denoising ve Round 2 dense mining işlemleri için bir taban oluşturacaktır.

---

## Open Questions

> [!IMPORTANT]
> 1. **Denoising Kosinüs Eşiği (0.85):** Denoising aşamasında 0.85 kosinüs benzerliği eşiği belirlenmiştir. Round 0 modeli eğitildikten sonra, Dev setindeki 60 rastgele örnek üzerinden manuel doğrulama yapıp bu eşiği (gerekirse 0.80 veya 0.90) revize edeceğiz. Bu doğrulama notunu Dev loglarına ekleyelim mi?
> 2. **Round 2 Başlangıç Zamanı:** Round 2 dinamik madenciliği (PassageBM25 ve Dense Hard Negatives) için Round 1 modelinin (B.1) eğitilmiş olması gerekmektedir. Round 1 eğitimini Colab'da tamamladıktan sonra, çıkan ağırlıkları Drive'a kaydedip Round 2 scriptine girdi olarak vereceğiz. Yolların Drive üzerinde `/models/` altında olmasını onaylıyor musunuz?

---

## Proposed Changes

Tüm kodlarımızı **[notebooks/04_bi_encoder/bootstrap_and_multi_round/](file:///c:/projects/kaggle-trendyol-e-ticaret-yar%C4%B1%C5%9Fmas%C4%B1-2026/notebooks/04_bi_encoder/bootstrap_and_multi_round/)** klasörü altında toplayacağız.

### 1. Veri Hazırlığı ve Bootstrap (Round 0)

#### [NEW] [split_query_grouped_data.py](file:///c:/projects/kaggle-trendyol-e-ticaret-yar%C4%B1%C5%9Fmas%C4%B1-2026/notebooks/04_bi_encoder/bootstrap_and_multi_round/split_query_grouped_data.py)
* Orijinal pozitif çiftleri sorgu gruplu (term_id bazlı) olarak ayırır: **%85 Train, %10 Dev, %5 Kilitli Test**. Sorgu sızıntısını (leakage) sıfırlar.

#### [NEW] [freeze_product_text.py](file:///c:/projects/kaggle-trendyol-e-ticaret-yar%C4%B1%C5%9Fmas%C4%B1-2026/notebooks/04_bi_encoder/bootstrap_and_multi_round/freeze_product_text.py)
* Cinsiyet/yaş kurtarma işlemlerini içeren vektörize dondurulmuş metin oluşturucusudur. `items_preprocessed.csv` dosyasını yazar.

#### [NEW] [train_bootstrap_model.py](file:///c:/projects/kaggle-trendyol-e-ticaret-yar%C4%B1%C5%9Fmas%C4%B1-2026/notebooks/04_bi_encoder/bootstrap_and_multi_round/train_bootstrap_model.py)
* **Round 0:** Orijinal pozitifler üzerinden `MultipleNegativesRankingLoss` (Triplet değil, sadece Query-Positive çiftleriyle in-batch contrastive) kullanarak bootstrap modelini eğitir.

---

### 2. Statik Negatifler ve Temizlik (Round 1)

#### [NEW] [mine_static_negatives.py](file:///c:/projects/kaggle-trendyol-e-ticaret-yar%C4%B1%C5%9Fmas%C4%B1-2026/notebooks/04_bi_encoder/bootstrap_and_multi_round/mine_static_negatives.py)
* **Round 1 (Statik Negatifler):** Katman 1 (Easy), Katman 2 (Structural - Zıtlıklar) ve Katman 3 (BM25 Hard) negatiflerini üretir.
* **Denoising:** Katman 2 için sadece E5 Cosine > 0.85 filtresini; Katman 3 için hem yapısal çakışma hem de Cosine filtresini uygular.
* **Soft Label:** Katman 2 ve 3 için `0.05` etiketini atar. Katman 1 için `0.0` etiketini korur.

#### [NEW] [train_round1_model.py](file:///c:/projects/kaggle-trendyol-e-ticaret-yar%C4%B1%C5%9Fmas%C4%B1-2026/notebooks/04_bi_encoder/bootstrap_and_multi_round/train_round1_model.py)
* Round 1 statik negatifleriyle ilk hafif Bi-Encoder modelini eğitir (hızlı, Round 2 dense mining'e taban sağlamak amacıyla).

---

### 3. Dinamik Negatifler ve İhracat (Round 2)

#### [NEW] [mine_dynamic_negatives.py](file:///c:/projects/kaggle-trendyol-e-ticaret-yar%C4%B1%C5%9Fmas%C4%B1-2026/notebooks/04_bi_encoder/bootstrap_and_multi_round/mine_dynamic_negatives.py)
* **Round 2 (Dinamik Negatifler):** `train_round1_model` ağırlıklarını kullanarak:
  - **PassageBM25:** Pozitif ürünün metnini sorgu gibi kullanarak aynı kategori (L1/L2) sınırında BM25 araması yapar.
  - **Dense Hard Negatives:** E5 uzayında sorguya en yakın adayları bulur, **SimANS kuralı** gereği top 1-5'i atlayıp 10-50 arasından seçer.
* Üretilen bu yeni dinamik negatifleri Round 1 statik negatiflerinin üzerine ekler (birleştirir).

#### [NEW] [export_ratio_datasets.py](file:///c:/projects/kaggle-trendyol-e-ticaret-yar%C4%B1%C5%9Fmas%C4%B1-2026/notebooks/04_bi_encoder/bootstrap_and_multi_round/export_ratio_datasets.py)
* Birleşen veri kümesinden **1:1, 1:2 ve 1:3** oranlarında train setlerini ve kilitli Val/Test setlerini ihraç eder.

---

## Verification Plan

### Automated Tests
* Veri bölme ve metin dondurma adımlarının yerelde test edilmesi:
  ```powershell
  python notebooks/04_bi_encoder/bootstrap_and_multi_round/split_query_grouped_data.py
  python notebooks/04_bi_encoder/bootstrap_and_multi_round/freeze_product_text.py
  ```

### Manual Verification
* **Round 0 Belge Doğrulaması:** Bootstrap model eğitim loglarında in-batch dışında sentetik negatif kullanılmadığı doğrulanacaktır.
* **Manuel Denoising Testi:** `mine_static_negatives.py` sonrasında her katmandan 20'şer (toplam 60) rastgele örnek çekilerek "False-Negative" oranının %5'in altında olduğu gözle kontrol edilecektir.
