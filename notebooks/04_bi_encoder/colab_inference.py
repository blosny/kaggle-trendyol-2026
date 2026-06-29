"""
Bu dosyanin tamamini kopyalayip Colab'da tek bir hucreye yapistirin.
Calisma zamani: T4 GPU
Amac: Egitilen e5-base modeli ile test verisi uzerinde tahmin uretmek.
"""

import warnings
warnings.filterwarnings("ignore")

import subprocess
subprocess.run(["pip", "install", "-q", "sentence-transformers", "datasets", "pandas", "tqdm"], check=True)

# ── 1. DRIVE + YOL ───────────────────────────────────────────────────────────
from google.colab import drive
import os

drive.mount('/content/drive', force_remount=True)

DATA_DIR       = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
MODEL_PATH     = '/content/drive/MyDrive/kaggle-trendyol-2026/models/e5-base-v1'
SUBMISSION_OUT = '/content/drive/MyDrive/kaggle-trendyol-2026/data/submission_baseline.csv'
CHECKPOINT_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/checkpoints/inference'
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ── 2. IMPORT ────────────────────────────────────────────────────────────────
import gc, pandas as pd, torch, re
import numpy as np
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer

# ── 3. VERI ON ISLEME FONKSIYONLARI (preprocessing.py ile ayni) ──────────────
def fix_gender(row):
    if row['gender'] == 'unknown':
        title_lower = str(row['title']).lower()
        if re.search(r'\b(kadın|kadin|kız|bayan)\b', title_lower): return 'kadın'
        elif re.search(r'\b(erkek)\b', title_lower): return 'erkek'
        elif re.search(r'\b(unisex)\b', title_lower): return 'unisex'
    return row['gender']

def fix_age_group(row):
    if row['age_group'] == 'unknown':
        title_lower = str(row['title']).lower()
        if re.search(r'\b(bebek|baby)\b', title_lower): return 'bebek'
        elif re.search(r'\b(çocuk|kız|erkek çocuk)\b', title_lower): return 'çocuk'
        elif re.search(r'\b(yetişkin|kadın|erkek|kadin|bayan)\b', title_lower): return 'yetişkin'
    return row['age_group']

def create_product_text(row):
    parts = []
    if row['brand'] != 'Bilinmeyen Marka': parts.append(str(row['brand']))
    parts.append(str(row['title']))
    category = str(row['category']).replace('/', ' > ')
    parts.append(f"[{category}]")
    demo = []
    if row['gender'] != 'unknown': demo.append(row['gender'])
    if row['age_group'] != 'unknown': demo.append(row['age_group'])
    if demo: parts.append(f"({' - '.join(demo)})")
    if pd.notna(row['attributes']) and str(row['attributes']) != 'unknown':
        attrs = str(row['attributes']).replace(':,', ':')
        parts.append(attrs)
    return " ".join(parts)

# ── 4. VERI YUKLEME VE ISLEME ─────────────────────────────────────────────────
print("Test verileri yukleniyor...")
items = pd.read_csv(f"{DATA_DIR}/items.csv")
terms = pd.read_csv(f"{DATA_DIR}/terms.csv")
test_pairs = pd.read_csv(f"{DATA_DIR}/submission_pairs.csv")

print("Urun metinleri olusturuluyor (Biraz surebilir)...")
items['brand'] = items['brand'].fillna('Bilinmeyen Marka')
items['gender'] = items.apply(fix_gender, axis=1)
items['age_group'] = items.apply(fix_age_group, axis=1)
items['product_text'] = items.apply(create_product_text, axis=1)

print("Test ciftleri birlestiriliyor...")
test_df = test_pairs.merge(terms, on='term_id', how='left')
test_df = test_df.merge(items[['item_id', 'product_text']], on='item_id', how='left')
test_df = test_df.dropna(subset=['query', 'product_text']).reset_index(drop=True)

# E5 modeli icin prefixler
test_df['query_e5'] = "query: " + test_df['query']
test_df['product_e5'] = "passage: " + test_df['product_text']
print(f"Toplam test edilecek cift: {len(test_df)}")

# Cok Onemli: RAM cokmesini (OOM) engellemek icin artik ihtiyacimiz olmayan devasal dataframe'leri siliyoruz
print("Bellek temizligi yapiliyor...")
del items
del terms
del test_pairs
gc.collect()

# ── 5. MODEL YUKLEME VE INFERENCE ────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
gc.collect()
torch.cuda.empty_cache()
print(f"Cihaz: {device}")

print(f"Egitilmis model yukleniyor: {MODEL_PATH}")
model = SentenceTransformer(MODEL_PATH)
model.max_seq_length = 128

print("Embeddings uretiliyor...")
# Inference'i hizlandirmak icin once tum benzersiz sorgulari ve urunleri kodluyoruz
unique_queries = test_df['query_e5'].unique()
unique_products = test_df['product_e5'].unique()

print(f"Benzersiz sorgular isleniyor ({len(unique_queries)})...")
query_embeds_path = os.path.join(CHECKPOINT_DIR, 'query_embeds.npy')
if os.path.exists(query_embeds_path):
    print("Sorgu vektorleri checkpoint'ten yukleniyor...")
    query_embeds_array = np.load(query_embeds_path)
else:
    query_embeds_array = model.encode(unique_queries, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
    np.save(query_embeds_path, query_embeds_array)
query_to_idx = {q: i for i, q in enumerate(unique_queries)}

print(f"Benzersiz urunler isleniyor ({len(unique_products)})...")
# Urunleri parcalara (chunk) bolerek isleyelim ki cokerse bastan baslamasin
PRODUCT_CHUNK_SIZE = 50000
product_embeds_list = []

num_chunks = int(np.ceil(len(unique_products) / PRODUCT_CHUNK_SIZE))
for i in range(num_chunks):
    start_idx = i * PRODUCT_CHUNK_SIZE
    end_idx = min((i + 1) * PRODUCT_CHUNK_SIZE, len(unique_products))
    
    chunk_file = os.path.join(CHECKPOINT_DIR, f'product_embeds_chunk_{i}.npy')
    
    if os.path.exists(chunk_file):
        print(f"Chunk {i+1}/{num_chunks} checkpoint'ten yukleniyor...")
        chunk_emb = np.load(chunk_file)
    else:
        print(f"Chunk {i+1}/{num_chunks} hesaplaniyor ({start_idx} - {end_idx})...")
        chunk_data = unique_products[start_idx:end_idx]
        chunk_emb = model.encode(chunk_data, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
        np.save(chunk_file, chunk_emb)
        
    product_embeds_list.append(chunk_emb)

print("Tum urun vektorleri birlestiriliyor...")
product_embeds_array = np.vstack(product_embeds_list)
del product_embeds_list
gc.collect()

prod_to_idx = {p: i for i, p in enumerate(unique_products)}

# ── 6. BENZERLIK HESAPLAMA VE SUBMISSION ─────────────────────────────────────
print("Benzerlik (Cosine Similarity) hesaplaniyor (Vektorel)...")

# Dataframe'deki stringleri index'e cevir
q_indices = test_df['query_e5'].map(query_to_idx).values
p_indices = test_df['product_e5'].map(prod_to_idx).values

# RAM'i korumak icin chunk'lar halinde hesapla
chunk_size = 100000
similarities = []

for i in tqdm(range(0, len(test_df), chunk_size), desc="Skorlaniyor"):
    # Chunk indexlerini al
    q_idx_chunk = q_indices[i:i+chunk_size]
    p_idx_chunk = p_indices[i:i+chunk_size]
    
    # Numpy matrislerini al
    q_chunk = query_embeds_array[q_idx_chunk]
    p_chunk = product_embeds_array[p_idx_chunk]
    
    # Dot product = Cosine Similarity (vektorler bastan normalize oldugu icin)
    sim = np.sum(q_chunk * p_chunk, axis=1)
    similarities.extend(sim.tolist())

test_df['score'] = similarities

# Threshold belirleme: Dagilima baktigimizda 90. yuzdelik dilim ~0.65 skorunda. 
# Yani 0.65 secersek test setinin en iyi %10'una "1" (Alakali) demis olacagiz.
THRESHOLD = 0.65
test_df['prediction'] = (test_df['score'] >= THRESHOLD).astype(int)

print(f"Threshold: {THRESHOLD}")
print(f"Tahmin dagilimi:\n{test_df['prediction'].value_counts()}")

submission = test_df[['id', 'prediction']]
submission.to_csv(SUBMISSION_OUT, index=False)
print(f"\nBasariyla kaydedildi: {SUBMISSION_OUT}")
print("Bu dosyayi indirip Kaggle'a yukleyebilirsiniz! 🚀")
