"""
Colab Cross-Encoder Tahmin (Inference) Scripti
Calisma zamani: T4 GPU
Amac: Egitilen Cross-Encoder ile 3.3 milyon cifti puanlayip Kaggle submission dosyasi hazirlamak.
"""
import warnings
warnings.filterwarnings("ignore")

import subprocess
subprocess.run(["pip", "install", "-q", "sentence-transformers", "pandas", "tqdm"], check=True)

from google.colab import drive
import os
drive.mount('/content/drive', force_remount=True)

import gc, pandas as pd, torch, re
import numpy as np
from tqdm.auto import tqdm
from sentence_transformers.cross_encoder import CrossEncoder

DATA_DIR       = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
MODEL_PATH     = '/content/drive/MyDrive/kaggle-trendyol-2026/models/cross-encoder-v3-balanced'
SUBMISSION_OUT = '/content/drive/MyDrive/kaggle-trendyol-2026/data/submission_cross_encoder_v3_balanced.csv'
CHECKPOINT_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/checkpoints/ce_inference_v3'
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ── 1. VERI ON ISLEME FONKSIYONLARI ──────────────────────────────────────────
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

# ── 2. VERI YUKLEME VE ISLEME ─────────────────────────────────────────────────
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
print(f"Toplam test edilecek cift: {len(test_df)}")

# RAM temizligi (OOM olmamasi icin)
del items
del terms
del test_pairs
gc.collect()

# ── 3. MODEL YUKLEME ─────────────────────────────────────────────────────────
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {device}")
print(f"Egitilmis model yukleniyor: {MODEL_PATH}")

model = CrossEncoder(MODEL_PATH, max_length=128)

# ── 4. CHUNK BAZLI INFERENCE (CHECKPOINT SISTEMI) ────────────────────────────
print("Skorlama basliyor (Çökme riskine karsı chunk'lar halinde diske kaydedilecek)...")

# Cross-Encoder (Query, Document) ciftlerini bekler
queries = test_df['query'].astype(str).values
products = test_df['product_text'].astype(str).values

CHUNK_SIZE = 100000
num_chunks = int(np.ceil(len(test_df) / CHUNK_SIZE))
all_scores_list = []

for i in range(num_chunks):
    start_idx = i * CHUNK_SIZE
    end_idx = min((i + 1) * CHUNK_SIZE, len(test_df))
    
    chunk_file = os.path.join(CHECKPOINT_DIR, f'score_chunk_{i}.npy')
    
    if os.path.exists(chunk_file):
        print(f"Chunk {i+1}/{num_chunks} checkpoint'ten yukleniyor...")
        chunk_scores = np.load(chunk_file)
    else:
        print(f"Chunk {i+1}/{num_chunks} hesaplaniyor ({start_idx} - {end_idx})...")
        # Çiftleri hazirla (örn: [ ["kırmızı elbise", "ürün metni 1"], ["mavi tişört", "ürün metni 2"] ])
        batch_pairs = [[q, p] for q, p in zip(queries[start_idx:end_idx], products[start_idx:end_idx])]
        
        # CrossEncoder dogrudan list of pairs alip skor(float) dondurur.
        # T4 icin batch_size 256 veya 512 uygundur, RAM uyarisi alirsaniz 128'e indirebilirsiniz.
        chunk_scores = model.predict(batch_pairs, batch_size=256, show_progress_bar=True)
        
        # Sonucu kaydet
        np.save(chunk_file, chunk_scores)
        
    all_scores_list.append(chunk_scores)

print("Tum sonuclar birlestiriliyor...")
all_scores = np.concatenate(all_scores_list)

test_df['score'] = all_scores

# ── 5. SUBMISSION ────────────────────────────────────────────────────────────
# Cross-Encoder num_labels=1 ile egitildiginde ciktilar sigmoid uzerinden gelir
# Gercek bir ikili siniflandirma oldugu icin esik degeri genelde# Eşiği threshold scriptinden çıkan en iyi F1 değerine göre değiştirin!
THRESHOLD = 0.35
print(f"\nTahmin dagilimi (Threshold={THRESHOLD}):")
test_df['prediction'] = (test_df['score'] >= THRESHOLD).astype(int)

print(f"\nTahmin dagilimi (Threshold={THRESHOLD}):\n{test_df['prediction'].value_counts()}")

submission = test_df[['id', 'prediction']]
submission.to_csv(SUBMISSION_OUT, index=False)
print(f"\nBasariyla kaydedildi: {SUBMISSION_OUT}")
print("Tebrikler! Bu dosyayi indirip Kaggle'a yukleyerek rekora kosabilirsiniz! 🚀")
