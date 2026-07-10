"""
Kaggle Trendyol 2026 - Model Doğrulama ve Değerlendirme (Evaluation) Scripti
Amaç: Eğitilen bir E5 Bi-Encoder modelini 'dev_positives.csv' seti üzerinde 
Recall@K ve MRR@K metrikleri ile test eder.
962k ürünü FAISS GPU üzerinde indeksleyerek tüm sorguları toplu aratır.
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from collections import defaultdict

try:
    import faiss
except ImportError:
    print("faiss-gpu kütüphanesi yükleniyor...")
    import subprocess
    subprocess.run(["pip", "install", "-q", "faiss-gpu"], check=True)
    import faiss

try:
    import sentence_transformers
except ImportError:
    import subprocess
    subprocess.run(["pip", "install", "-q", "sentence-transformers"], check=True)
from sentence_transformers import SentenceTransformer

def get_paths():
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=True)
        data_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
        model_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/models'
    except ImportError:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../data'))
        model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../models'))
        
    return {
        'dev_pos': os.path.join(data_dir, 'dev_positives.csv'),
        'items': os.path.join(data_dir, 'items_preprocessed.csv'),
        'terms': os.path.join(data_dir, 'terms.csv'),
        'model_dir': model_dir
    }

def main():
    # Model ismi veya tam yolu parametre olarak alınabilir
    # Varsayılan olarak deneme yapmak istediğimiz modelin klasör adını yazıyoruz
    model_name = "bi_encoder-e5-ratio-1-3" # Karşılaştırmak istediğiniz model klasörü
    
    paths = get_paths()
    model_path = os.path.join(paths['model_dir'], model_name)
    
    print(f"Değerlendirilecek Model: {model_path}")
    if not os.path.exists(model_path):
        print(f"Hata: Model klasörü bulunamadı: {model_path}")
        sys.exit(1)
        
    # Verileri Yükle
    print("Veri setleri yükleniyor...")
    dev_df = pd.read_csv(paths['dev_pos'])
    items_df = pd.read_csv(paths['items'])
    terms_df = pd.read_csv(paths['terms'])
    
    query_dict = dict(zip(terms_df['term_id'], terms_df['query']))
    
    # Model Yükle
    print("Model yükleniyor...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_path, device=device)
    model.max_seq_length = 384
    
    # 1. Tüm Ürünleri FAISS İndeksine Al
    print("\n[FAISS] Ürün embeddingleri çıkarılıyor (Büyük Veri)...")
    corpus_texts = ["passage: " + str(p) for p in items_df['product_text']]
    corpus_ids = list(items_df['item_id'])
    
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu"):
            corpus_embeddings = model.encode(corpus_texts, batch_size=1024, show_progress_bar=True, normalize_embeddings=True)
            
    dim = corpus_embeddings.shape[1]
    faiss_index = faiss.IndexFlatIP(dim)
    if device == "cuda":
        res = faiss.StandardGpuResources()
        gpu_index = faiss.index_cpu_to_gpu(res, 0, faiss_index)
        gpu_index.add(corpus_embeddings.astype('float32'))
    else:
        gpu_index = faiss_index
        gpu_index.add(corpus_embeddings.astype('float32'))
        
    print(f"FAISS İndeksi hazır. Ürün sayısı: {gpu_index.ntotal}")
    
    # 2. Doğrulama Sorgularını Vektörize Et
    print("\nDoğrulama sorguları vektörize ediliyor...")
    # Sadece dev setindeki benzersiz sorguları bulalım
    unique_term_ids = dev_df['term_id'].unique()
    unique_q_texts = ["query: " + str(query_dict[qid]) for qid in unique_term_ids]
    
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu"):
            query_embeddings = model.encode(unique_q_texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
            
    # 3. Toplu Arama (Batch Search)
    print("FAISS üzerinden toplu arama yapılıyor...")
    top_k = 100
    D, I = gpu_index.search(query_embeddings.astype('float32'), top_k)
    print("Arama tamamlandı!")
    
    # Sonuçları sorgu ID'sine göre haritala
    query_to_retrieved = {}
    for idx, qid in enumerate(unique_term_ids):
        query_to_retrieved[qid] = [corpus_ids[item_idx] for item_idx in I[idx]]
        
    # 4. Metriklerin Hesaplanması (Recall@K ve MRR)
    # dev_df her satırda (term_id, item_id) yani gerçek pozitif çiftleri içerir
    print("\nMetrikler hesaplanıyor...")
    recalls = {1: [], 5: [], 10: [], 50: [], 100: []}
    mrrs = []
    
    for row in dev_df.itertuples(index=False):
        qid = row.term_id
        gt_item = row.item_id
        
        retrieved = query_to_retrieved.get(qid, [])
        
        # Rank bul
        try:
            rank = retrieved.index(gt_item) # 0-indexed rank
        except ValueError:
            rank = -1
            
        # Recall@K
        for k in recalls.keys():
            if rank != -1 and rank < k:
                recalls[k].append(1.0)
            else:
                recalls[k].append(0.0)
                
        # MRR@10
        if rank != -1 and rank < 10:
            mrrs.append(1.0 / (rank + 1))
        else:
            mrrs.append(0.0)
            
    print("\n" + "="*50)
    print(f"📊 MODEL EVALUATION RAPORU: {model_name}")
    print("="*50)
    for k in sorted(recalls.keys()):
        score = np.mean(recalls[k]) * 100
        print(f"Recall@{k:<3}: {score:.2f}%")
    print(f"MRR@10    : {np.mean(mrrs):.4f}")
    print("="*50)

if __name__ == '__main__':
    main()
