# 🛍️ BTK × Trendyol Datathon 2026

> **Metrik:** Macro-averaged F1 Score  
> **Kaggle Süresi:** 26 Haziran – 17 Temmuz 2026  
> **Kaggle Yarışması:** [btk-ve-trendyol-datathon-2026](https://www.kaggle.com/competitions/btk-ve-trendyol-datathon-2026)

---

## 📋 İçindekiler

- [Görev Tanımı](#görev-tanımı)
- [Veri Seti](#veri-seti)
- [Değerlendirme](#değerlendirme)
- [Proje Yapısı](#proje-yapısı)
- [Takım](#takım)
- [Submission Geçmişi](#submission-geçmişi)
- [📖 Literatür Özeti](LITERATURE.md)
- [📚 Kaynakça](docs/KAYNAKCA.md)
- [👥 Takım Görev Dağılımı](docs/TEAM_PLAN.md)
- [🗺️ Yol Haritası](ROADMAP.md)

---

## 🎯 Görev Tanımı

Verilen bir **(arama terimi, ürün)** çifti için:
- `1` → **Relevant** (Alakalı)
- `0` → **Irrelevant** (Alakasız)

tahmin eden bir binary sınıflandırma modeli geliştirmek.

**Kritik Not:** Eğitim verisi yalnızca **pozitif** (label=1) çiftlerden oluşmaktadır. Negatif örnekleri modele öğretmek için kendi negatif örnek üretme stratejimizi belirlememiz gerekiyor.

---

## 📂 Veri Seti

| Dosya | Boyut | Açıklama |
|-------|-------|----------|
| `data/items.csv` | ~402 MB | Ürün kataloğu (962.873 ürün) |
| `data/terms.csv` | ~1.6 MB | Arama terimi kataloğu |
| `data/training_pairs.csv` | ~12 MB | Eğitim çiftleri (yalnızca pozitif) |
| `data/submission_pairs.csv` | ~171 MB | Test çiftleri (tahmin yapılacak) |
| `data/sample_submission.csv` | ~71 MB | Örnek submission formatı |

**Veri Sözlüğü:**

`items.csv` kolonları:
- `item_id` — Hash tabanlı ürün kimliği
- `title` — Ürün başlığı
- `category` — Kategori hiyerarşisi (örn. `ayakkabı/spor ayakkabı/sneaker`)
- `brand` — Marka
- `gender` — Cinsiyet etiketi (`kadın`, `erkek`, `unisex`, `unknown`)
- `age_group` — Yaş grubu (`yetişkin`, `çocuk`, `bebek`, `unknown`)
- `attributes` — `anahtar: değer` formatında ürün özellikleri

`terms.csv` kolonları:
- `term_id` — Hash tabanlı arama terimi kimliği
- `query` — Arama terimi metni

---

## 📊 Değerlendirme

**Macro-averaged F1 Score:**

$$F1_{macro} = \frac{F1_{class=0} + F1_{class=1}}{2}$$

Her iki sınıf için F1 ayrı hesaplanır ve eşit ağırlıkta ortalaması alınır.

---

## 📁 Proje Yapısı

```
kaggle-trendyol-2026/
│
├── data/                          # Ham veri dosyaları (git'e eklenmez)
│   ├── items.csv
│   ├── terms.csv
│   ├── training_pairs.csv
│   ├── submission_pairs.csv
│   └── sample_submission.csv
│
├── documentation/                 # Makaleler ve referans PDF'ler
│
├── notebooks/                     # Keşif ve deney notebookları
│   ├── 01_eda/                    # Exploratory Data Analysis
│   ├── 02_negative_sampling/      # Negatif örnek üretme stratejileri
│   ├── 03_feature_engineering/    # Özellik mühendisliği
│   ├── 04_modeling/               # Model deneyleri
│   └── 05_ensemble/               # Ensemble ve son tahminler
│
├── src/                           # Yeniden kullanılabilir Python modülleri
│   ├── data/                      # Veri yükleme ve ön işleme
│   ├── features/                  # Özellik üretme fonksiyonları
│   ├── models/                    # Model sınıfları ve eğitim pipeline'ı
│   └── utils/                     # Genel yardımcı fonksiyonlar
│
├── submissions/                   # Kaggle'a gönderilen submission CSV'leri
│   └── KAYNAKCA.md                # Referanslar ve kaynakça
│
├── README.md                      # Bu dosya
├── roadmap.md                     # Yol haritası ve görev takibi
├── literature.md                  # Makale özetleri ve literatür
├── team_plan.md                   # Takım görev dağılımı
├── requirements.txt               # Python bağımlılıkları
└── .gitignore                     # Git ignore kuralları
```

---

## 👥 Takım

| İsim | GitHub |
|------|--------|
| Taha Buğra Çiçek | [@blosny](https://github.com/blosny) |
| Muhammed Beşir Kesen | [@mbesirkesen](https://github.com/mbesirkesen) |
| Rümeysa Kaya | [@Rmueysa](https://github.com/Rmueysa) |
| Leyla Erdoğan | [@leylaerdgn](https://github.com/leylaerdgn) |
| Feleknaz Şanlı | [@Feleknazsnl](https://github.com/Feleknazsnl) |

---

## 📈 Submission Geçmişi

| Tarih | Versiyon | Yaklaşım | Public LB | Private LB | Notlar |
|-------|----------|----------|-----------|------------|--------|
| 28.06.2026 | v0.1 | Baseline (Bi-Encoder e5-base, thr=0.85) | 0.23 | — | Threshold çok yüksek seçildi, positive class aşırı düşük kaldı. (5k/3.3M) |
| 28.06.2026 | v0.2 | Baseline (Bi-Encoder e5-base, thr=0.65) | 0.59 | — | Eşik değeri dağılıma göre düzeltildi. Skor fırladı ancak Cross-Encoder şart. |

---