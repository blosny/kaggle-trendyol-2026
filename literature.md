# 📖 Literatür Özeti — Trendyol Arama Alaka Düzeyi Yarışması

> **Oluşturulma Tarihi:** 26 Haziran 2026  
> **Kapsam:** Yarışmayla doğrudan ilgili 4 akademik makale + Trendyol TY-ecomm-embed model kartı

---

## 1. ANCE: Approximate Nearest Neighbor Negative Contrastive Learning for Dense Text Retrieval
**Xiong et al., Microsoft Research — arXiv:2007.00808 (2020)**  
📄 Dosya: `documentation/2007.00808v2.pdf`

### Makale Ne Söylüyor?

Dense retrieval (yoğun temsil tabanlı arama) modellerinin BM25'i aşamamasının temel nedenini teorik olarak kanıtlıyor: **In-batch local negatives** (batch içindeki negatifler) bilgisizdir, gradient normlarını küçültür ve öğrenmeyi yavaşlatır.

### Önerilen Çözüm: ANCE

Eğitim esnasında negatif örnekler **tüm korpustan globally** seçilir. Bunun için:
1. Modelin anlık checkpoint'i ile tüm corpus encode edilir
2. ANN (Approximate Nearest Neighbor) indeksi oluşturulur
3. En yakın ama pozitif olmayan örnekler "hard negative" olarak seçilir
4. Model güncellendikçe indeks de asenkron şekilde yenilenir

### Bizim İçin Ne Anlam İfade Ediyor?

> 💡 **Doğrudan Uygulama:** Yarışmada eğitim verimiz sadece pozitif çiftlerden oluşuyor. In-batch negatives ile başlasak da ANCE stratejisini mutlaka denemeliyiz.

| Strateji | Gradient Normu | Convergence | Önerilen Sıra |
|----------|---------------|-------------|---------------|
| Random | Çok küçük | Yavaş | 1. (Baseline) |
| In-batch | Küçük | Orta | 2. |
| BM25 Negatif | Orta | İyi | 3. |
| **ANCE (Global Hard Neg)** | **Büyük** | **Hızlı** | **4. (Final)** |

**Kritik Sonuç:** MS MARCO'da ANCE, BM25 baseline'ını 2-3 puan geçti. Benzer kazanım bizim yarışmamızda da beklenir.

---

## 2. SimCSE: Simple Contrastive Learning of Sentence Embeddings
**Gao, Yao & Chen, Princeton University — arXiv:2104.08821 (2021)**  
📄 Dosya: `documentation/2104.08821v4.pdf`

### Makale Ne Söylüyor?

Cümle embedding kalitesini iki boyutta ölçer: **Alignment** (pozitif çiftlerin birbirine yakınlığı) ve **Uniformity** (temsil uzayının homojenliği). Pretrained BERT embeddingleri **anisotropic** (bazı yönlerde sıkışmış) olduğundan bu ikisi genellikle bozuk olur.

### İki Temel Yaklaşım

**Unsupervised SimCSE:**
```
Aynı cümleyi → Encoder'dan 2 kez geçir (farklı dropout mask)
Bu iki çıktı pozitif çift → In-batch diğerleri negatif
```
Dropout, minimal data augmentation gibi davranır. Representation collapse'u önler.

**Supervised SimCSE:**
```
NLI verisi: Entailment çiftleri → Pozitif
            Contradiction çiftleri → Hard Negatif
            In-batch diğerleri → Easy Negatif
```
Contradiction'ı hard negative olarak kullanmak BÜYÜK fark yaratıyor.

### Bizim İçin Ne Anlam İfade Ediyor?

> 💡 **Doğrudan Uygulama:** TY-ecomm-embed'i fine-tune etmek için SimCSE yaklaşımını kullanabiliriz.

**Yarışmaya adaptasyon:**
- **Pozitif:** Eğitim setindeki (query, product) çiftleri
- **Hard Negatif:** Aynı kategoriden ama farklı ürün — "contradiction" analojisi
- **Easy Negatif:** In-batch rastgele ürünler — "neutral/unrelated" analojisi

**Sonuç:** Supervised SimCSE, unsupervised'dan ~5 puan daha iyi STS performansı sağlıyor. Hard negative'lerin eklenmesi kritik.

---

## 3. TurkEmbed4Retrieval: Turkish Embedding Model for Retrieval Task
**Ezerceli et al., Newmind AI / Işık Üniversitesi — arXiv:2511.07595 (2025)**  
📄 Dosya: `documentation/2511.07595v1.pdf`  
🌐 IEEE SIU 2025 Konferansı — DOI: 10.1109/SIU66497.2025.11112338

### Makale Ne Söylüyor?

Türkçe bilgi getirme (information retrieval) için özel bir embedding modeli. 3 aşamalı ardışık eğitim:

1. **GTE-multilingual-base** (305M param) temel model olarak seçildi
2. **ALL-NLI-TR** (482K örnek) üzerinde `MultipleNegativesRankingLoss` ile eğitim → TurkEmbed
3. **STSB-TR** üzerinde `CoSENT Loss` ile ince ayar
4. **MS-MARCO-TR** (1M sorgu-belge çifti) üzerinde `Cached Multiple Negatives Ranking Loss` → **TurkEmbed4Retrieval**

### Performans Sonuçları (SciFact-TR)

| Metrik | TurkEmbed4Retrieval | Turkish-colBERT | İyileşme |
|--------|--------------------|-----------------|---------:|
| Precision @1 | **0.7116** | 0.4838 | **+47%** |
| Precision @5 | **0.9003** | 0.6785 | **+33%** |
| Precision @10 | **0.9417** | 0.7552 | **+25%** |
| MRR@10 | **0.8221** | 0.5688 | **+45%** |

### Bizim İçin Ne Anlam İfade Ediyor?

> 💡 **Doğrudan Uygulama:** Fine-tuning metodolojisi bizim yarışmamıza birebir uygulanabilir.

**Kritik Bulgular:**
- GTE-multilingual-base, Türkçe için üstün temel model
- Cached Multiple Negatives Ranking Loss + **batch_size=1024** → performans peak'i
- Batch size büyüdükçe performans artıyor (4096'ya kadar devam ediyor teorik olarak)
- Retrieval'a fine-tune ettikten sonra STS performansı biraz düşüyor → **Trade-off var**

---

## 4. KDD Cup 2022 Winning Solution Paper
**arXiv:2208.00084 — Kazanan Çözüm Raporu**  
📄 Dosya: `documentation/2208.00084v2.pdf`  

> ⚠️ **Not:** Bu PDF indirilirken yanlış bir arXiv ID'si çekilmiş olabilir (Poisson matematiği çıktı). Doğru makale için: [arxiv.org/abs/2208.00084](https://arxiv.org/abs/2208.00084) adresinden "A Winning Solution of KDD CUP 2022 ESCI Challenge for Improving Product Search" başlıklı makaleyi indirmeniz önerilir.

### Bilinen Kazanan Teknikler (Araştırma Özetinden):

**Amazon ESCI Challenge (KDD Cup 2022):**
- (query, product) çiftleri → ESCI etiketleri (Exact, Substitute, Complement, Irrelevant)
- Bizim yarışmamızla neredeyse birebir aynı problem yapısı

**Kazanan Teknikler (day-day-up ekibi):**
| Teknik | Açıklama |
|--------|----------|
| Query-TF-IDF Keyword Extraction | Ürün başlığından query-aware keyword çıkarma |
| Self-Distillation | Modelin kendi çıktısıyla yeniden eğitimi |
| Adversarial Training (FGM) | Gürültüye dayanıklılık için FGM |
| R-Drop | Regularized dropout ile tutarlılık |
| EMA (Exponential Moving Average) | Model ağırlıklarını smooth etme |
| Multi-task Learning | Sınıflandırma + sıralama birlikte |
| Agresif Ensemble | Farklı model çıktılarını blend etme |

---

## 5. Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0
**Trendyol AI Team — HuggingFace (2025)**  
🔗 [huggingface.co/Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0](https://huggingface.co/Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0)  
📸 Ekran görüntüsü mevcut

### Model Detayları

| Özellik | Değer |
|---------|-------|
| Temel Model | `Alibaba-NLP/gte-multilingual-base` (distilled) |
| Mimari | Sentence-Transformer |
| Max Sequence Length | 384 token |
| Embedding Boyutu | 768 dim (Matryoshka: 768/512/128) |
| Benzerlik Metriği | Cosine Similarity |
| Lisans | Apache-2.0 |
| Desteklenen Diller | tr, ar, en, de, bg, hu, ro, sk, pl, cs, el |
| Yayın Tarihi | Mayıs 2025 |
| Parametre Sayısı | ~305M |
| İndirme Sayısı | 17.933 (toplam) |

### Eğitim Verisi
- Trendyol arama logları ve ürün verileri
- Türkçe-İngilizce çeviri çiftleri
- E-ticaret özel veri setleri

### Kullanım

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0')

# Query embedding
query = "erkek spor ayakkabı"
product_text = "title: Adidas Gazelle Erkek Beyaz Sneaker | category: ayakkabı/spor ayakkabı/sneaker | brand: adidas"

q_emb = model.encode(query, normalize_embeddings=True)
p_emb = model.encode(product_text, normalize_embeddings=True)

similarity = float(q_emb @ p_emb.T)
```

### Bizim İçin Ne Anlam İfade Ediyor?

> 🔥 **Bu yarışmanın ev sahibi Trendyol'un kendi embedding modeli!** Veri seti Trendyol'dan geldiği için bu model büyük ihtimalle benzer verilerle eğitilmiş.

**Avantajlar:**
1. Domain-specific: E-ticaret ürünlerine göre özelleştirilmiş
2. Türkçe doğal destek: 11 dil, Türkçe öncelikli
3. Matryoshka embedding: İnference hızı için 128 dim kullanılabilir
4. GTE-multilingual-base: Güçlü temel model

**Strateji:** Bu modeli başlangıç noktası olarak kullan → SimCSE + ANCE tekniğiyle fine-tune et

---

## 🔗 Paylaşılan Linkler

| Link | İçerik |
|------|--------|
| [ResearchGate](https://www.researchgate.net/publication/398579517_Semantic_Search_on_Turkish_E-Commerce_Data_Benchmarking_Language_Models) | Civelek et al. 2025 — Türkçe E-Ticaret Semantic Search Benchmark |
| [LinkedIn (Dr. Tolga Kalayci)](https://www.linkedin.com/posts/dr-tolga-ahmet-kalayci-61524314_trendyolty-ecomm-embed-multilingual-base-v120-share-7325759743141056512-qHD5/) | TY-ecomm-embed duyurusu |
| [Toolify](https://www.toolify.ai/ai-model/trendyol-ty-ecomm-embed-multilingual-base-v1-2-0) | Model açıklaması |
| [LinkedIn (Emre Tolga Ayan)](https://www.linkedin.com/posts/emre-tolga-ayan_trendyoltech-trendyolllm-share-7325751253680955392-wQjv/) | TrendyolTech duyurusu |
| [HuggingFace](https://huggingface.co/Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0) | Model kartı ve dosyalar |

---

## 🗺️ Literatürden Çıkarılan Strateji Haritası

```
Aşama 1: Baseline (Hızlı İlk Submission)
└── BM25 (Türkçe tokenization) + threshold optimizasyonu
    → Beklenen F1: ~0.65-0.70

Aşama 2: Embedding Baseline
└── TY-ecomm-embed cosine similarity + threshold
    → Beklenen F1: ~0.75-0.80

Aşama 3: Fine-tuned Bi-encoder (Ana Model)
└── TY-ecomm-embed + SimCSE loss + ANCE hard negatives
    Eğitim: MultipleNegativesRankingLoss, batch_size≥512
    → Beklenen F1: ~0.82-0.87

Aşama 4: Cross-encoder Reranker
└── BERT cross-encoder (query [SEP] title [SEP] category [SEP] attributes)
    Hard negative mining ile eğitim
    → Beklenen F1: ~0.86-0.90

Aşama 5: Ensemble
└── Bi-encoder + Cross-encoder + LightGBM (feature-based)
    Threshold optimizasyonu (F1 için)
    → Beklenen F1: ~0.88-0.92
```

---

## ⚡ Pratik Çıkarımlar (ÖZET)

| Konu | Öğrenilen | Kaynak |
|------|-----------|--------|
| Negatif örnekleme | In-batch iyi başlangıç, global ANCE en iyi | ANCE (2007.00808) |
| Hard negative | Contradiction/same-category ürünler kritik | SimCSE (2104.08821) |
| Batch size | Büyük batch → Daha iyi negatif çeşitliliği (≥512) | TurkEmbed4Retrieval |
| Temel model | TY-ecomm-embed → GTE-multilingual-base | HuggingFace |
| Fine-tune loss | `MultipleNegativesRankingLoss` veya `CachedMultipleNegativesRankingLoss` | TurkEmbed4Retrieval |
| Ensemble | Zorunlu, tek model yeterli değil | KDD Cup 2022 |
| Türkçe dil | Agglutinative, büyük batch daha önemli | TurkEmbed4Retrieval |
