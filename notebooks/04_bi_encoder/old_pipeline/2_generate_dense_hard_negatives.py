"""
Colab Dense Hard Negative Mining Scripti
Amaç: Eğitilmiş Bi-Encoder modelini kullanarak her bir arama sorgusu için
vektörel olarak birbirine çok benzeyen ama aslında yanlış olan (False Positive)
çeldirici ürünleri (Hard Negatives) bulmak ve yeni bir eğitim seti oluşturmak.
"""
import warnings
warnings.filterwarnings("ignore")

import subprocess
subprocess.run(["pip", "install", "-q", "sentence-transformers", "pandas", "tqdm", "torch"], check=True)

from google.colab import drive
import os
import pandas as pd
import numpy as np
import torch
import re
from tqdm.auto import tqdm
from sentence_transformers import SentenceTransformer

drive.mount('/content/drive', force_remount=True)

DATA_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
MODEL_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/models/e5-base-v1'
OUT_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/data/train_with_balanced_negatives.csv'

# --- 1. VERİ YÜKLEME VE ÖN İŞLEME ---
print("Veriler yükleniyor...")
items = pd.read_csv(f"{DATA_DIR}/items.csv")
terms = pd.read_csv(f"{DATA_DIR}/terms.csv")
train_pairs = pd.read_csv(f"{DATA_DIR}/training_pairs.csv")

def create_product_text(row):
    parts = []
    brand = str(row['brand']) if pd.notna(row['brand']) else 'Bilinmeyen Marka'
    if brand != 'Bilinmeyen Marka': parts.append(brand)
    parts.append(str(row['title']))
    category = str(row['category']).replace('/', ' > ') if pd.notna(row['category']) else ''
    parts.append(f"[{category}]")
    return " ".join(parts)

print("Ürün metinleri oluşturuluyor...")
items['product_text'] = items.apply(create_product_text, axis=1)

# Hızlı erişim sözlükleri
query_dict = dict(zip(terms['term_id'], terms['query']))
product_dict = dict(zip(items['item_id'], items['product_text']))

unique_queries = train_pairs['term_id'].unique()
unique_items = items['item_id'].unique()

print(f"Toplam benzersiz sorgu: {len(unique_queries)}")
print(f"Toplam benzersiz ürün: {len(unique_items)}")

# --- 2. MODEL YÜKLEME VE EMBEDDING ÜRETİMİ ---
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Model yükleniyor: {MODEL_PATH} ({device})")
model = SentenceTransformer(MODEL_PATH, device=device)

# Prefixler (E5 modeli için)
query_texts = ["query: " + query_dict[qid] for qid in unique_queries]
product_texts = ["passage: " + product_dict[iid] for iid in unique_items]

print("Sorgu Vektörleri Üretiliyor...")
query_embeds = model.encode(query_texts, batch_size=256, show_progress_bar=True, convert_to_tensor=True, normalize_embeddings=True)

print("Ürün Vektörleri Üretiliyor (Bu işlem biraz sürebilir)...")
product_embeds = model.encode(product_texts, batch_size=256, show_progress_bar=True, convert_to_tensor=True, normalize_embeddings=True)

# Gerçek pozitif eşleşmeleri saklayalım (yanlışlıkla negatife almayalım diye)
positive_pairs_dict = {}
for _, row in train_pairs.iterrows():
    qid, iid = row['term_id'], row['item_id']
    if qid not in positive_pairs_dict:
        positive_pairs_dict[qid] = set()
    positive_pairs_dict[qid].add(iid)

# --- 3. HARD NEGATIVE MINING (GPU İLE MATRİS ÇARPIMI) ---
print("Hard Negative Mining (Semantik Çeldiriciler) hesaplanıyor...")

new_dataset = []
# RAM şişmesin diye sorguları chunk'lar halinde çarpalım
CHUNK_SIZE = 1000
for start_idx in tqdm(range(0, len(unique_queries), CHUNK_SIZE)):
    end_idx = min(start_idx + CHUNK_SIZE, len(unique_queries))
    q_chunk = query_embeds[start_idx:end_idx] # Shape: (CHUNK_SIZE, 768)
    
    # Cosine Similarity: q_chunk * product_embeds^T
    # Matrix çarpımı çok hızlıdır.
    similarity_matrix = torch.matmul(q_chunk, product_embeds.T) # Shape: (CHUNK_SIZE, Num_Products)
    
    # Her sorgu için en çok benzeyen 100 ürünü bul
    top_k = 100
    top_scores, top_indices = torch.topk(similarity_matrix, k=top_k, dim=1)
    
    top_indices = top_indices.cpu().numpy()
    
    for i in range(len(q_chunk)):
        qid = unique_queries[start_idx + i]
        true_positives = positive_pairs_dict.get(qid, set())
        
        # Orijinal Pozitifleri ekle
        for iid in true_positives:
            new_dataset.append({'term_id': qid, 'item_id': iid, 'query': query_dict[qid], 'product_text': product_dict[iid], 'label': 1})
            
        # Top 100 içinden gerçek pozitif OLMAYAN 3 rastgele Hard Negative seç
        candidate_indices = top_indices[i]
        candidate_items = [unique_items[idx] for idx in candidate_indices]
        
        hard_negatives = [iid for iid in candidate_items if iid not in true_positives]
        
        # 1. HARD NEGATIVES (Zorlu Çeldiriciler)
        # Çok fazla olmasın diye 7 tane Hard Negative alıyoruz
        selected_hn = hard_negatives[:7]
        for hn_iid in selected_hn:
            new_dataset.append({'term_id': qid, 'item_id': hn_iid, 'query': query_dict[qid], 'product_text': product_dict[hn_iid], 'label': 0})
            
        # 2. EASY NEGATIVES (Kolay Çeldiriciler - Yıkıcı Unutmayı Engellemek İçin)
        # Rastgele 7 tane de kolay çeldirici ekliyoruz.
        import random
        easy_negatives = []
        while len(easy_negatives) < 7:
            rand_idx = random.randint(0, len(unique_items) - 1)
            candidate = unique_items[rand_idx]
            if candidate not in true_positives and candidate not in selected_hn:
                easy_negatives.append(candidate)
                
        for en_iid in easy_negatives:
            new_dataset.append({'term_id': qid, 'item_id': en_iid, 'query': query_dict[qid], 'product_text': product_dict[en_iid], 'label': 0})
            
# DataFrame'e çevir ve karıştır
print("Veri Seti Oluşturuluyor...")
final_df = pd.DataFrame(new_dataset)
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Toplam Yeni Veri Seti Boyutu: {len(final_df)}")
print(f"Label Dağılımı:\n{final_df['label'].value_counts()}")

print("Google Drive'a kaydediliyor...")
final_df.to_csv(OUT_PATH, index=False)
import time
time.sleep(3)
print(f"İşlem Tamamlandı! Dosya konumu: {OUT_PATH}")
