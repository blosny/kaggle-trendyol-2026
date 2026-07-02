"""
Kaggle Trendyol 2026 - Adım 7-8 (Round 2): Dinamik Negatif Madenciliği ve Oran Setleri
Amaç: 'bi_encoder-e5-round1' modelini (ve FAISS GPU) kullanarak vektörel uzaydaki en zor 
negatifleri bulmaktır.
- Katman 4: Passage BM25 Hard (Label: 0.1)
- Katman 5: Dense Hard Negatives (Label: 0.1)
Üretilen dinamik negatifler ile Round 1 statik negatifleri harmanlanır, 
Ardından model oranlarına göre (1:1, 1:2, 1:3) final veri setleri dışarı aktarılır.
"""

import os
import sys
import subprocess
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

try:
    import faiss
except ImportError:
    print("faiss-gpu kütüphanesi yükleniyor...")
    subprocess.run(["pip", "install", "-q", "faiss-gpu"], check=True)
    import faiss
    
try:
    import rank_bm25
except ImportError:
    subprocess.run(["pip", "install", "-q", "rank-bm25"], check=True)
from rank_bm25 import BM25Okapi

try:
    import sentence_transformers
except ImportError:
    subprocess.run(["pip", "install", "-q", "sentence-transformers"], check=True)
from sentence_transformers import SentenceTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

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
        'train_round1': os.path.join(data_dir, 'train_round1_with_negatives.csv'),
        'items': os.path.join(data_dir, 'items_preprocessed.csv'),
        'terms': os.path.join(data_dir, 'terms.csv'),
        'round1_model': os.path.join(model_dir, 'bi_encoder-e5-round1'),
        'out_1_1': os.path.join(data_dir, 'train_final_ratio_1_1.csv'),
        'out_1_2': os.path.join(data_dir, 'train_final_ratio_1_2.csv'),
        'out_1_3': os.path.join(data_dir, 'train_final_ratio_1_3.csv')
    }

def main():
    paths = get_paths()
    
    print("Veriler yükleniyor...")
    if not os.path.exists(paths['round1_model']):
        print(f"Hata: Round 1 Modeli bulunamadı ({paths['round1_model']}). Lütfen önce train_round1_model.py çalıştırın.")
        sys.exit(1)
        
    round1_df = pd.read_csv(paths['train_round1'])
    items_df = pd.read_csv(paths['items'])
    
    # Tüm pozitifleri grupla ki negatif olarak tekrar seçmeyelim
    positive_pairs = defaultdict(set)
    positives_df = round1_df[round1_df['label'] == 1.0]
    for _, row in positives_df.iterrows():
        positive_pairs[row['term_id']].add(row['item_id'])
        
    product_dict = dict(zip(items_df['item_id'], items_df['product_text']))
    
    print("Model yükleniyor...")
    device = "cuda"
    model = SentenceTransformer(paths['round1_model'], device=device)
    
    # ---------------------------------------------------------
    # 1. FAISS DENSE INDEX OLUŞTURMA (Katman 5 için)
    # ---------------------------------------------------------
    print("\n[KATMAN 5] Tüm Ürünlerin Dense Embeddingleri Çıkarılıyor (FAISS)...")
    corpus_texts = ["passage: " + str(p) for p in items_df['product_text']]
    corpus_ids = list(items_df['item_id'])
    
    # Batch halinde ürünleri vektörize edelim
    import torch
    with torch.no_grad():
        corpus_embeddings = model.encode(corpus_texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
    
    dim = corpus_embeddings.shape[1]
    # L2 normalize edilmiş embeddinglerde Inner Product = Cosine Similarity
    faiss_index = faiss.IndexFlatIP(dim)
    res = faiss.StandardGpuResources()
    gpu_index_flat = faiss.index_cpu_to_gpu(res, 0, faiss_index)
    gpu_index_flat.add(corpus_embeddings.astype('float32'))
    print(f"FAISS İndeksi hazır. Toplam ürün: {gpu_index_flat.ntotal}")

    # ---------------------------------------------------------
    # 2. KATMAN 4 & 5 MADENCİLİĞİ
    # ---------------------------------------------------------
    print("\nBM25 Index hazırlanıyor (Katman 4 için)...")
    tokenized_corpus = [str(doc).lower().split() for doc in items_df['product_text']]
    bm25 = BM25Okapi(tokenized_corpus)
    
    unique_queries = positives_df[['term_id', 'query']].drop_duplicates()
    
    print("Dinamik Madencilik (Query bazlı arama) başlatılıyor...")
    # Performans için sorguları batch yapabiliriz ancak karmaşık madencilik mantığı 
    # nedeniyle (hem bm25 hem faiss) iteratif yapmak daha güvenli. Colab'da tqdm hızı yüksek olacaktır.
    
    dynamic_negatives = []
    
    for _, row in tqdm(unique_queries.iterrows(), total=len(unique_queries)):
        qid = row['term_id']
        q_text = str(row['query'])
        q_text_e5 = "query: " + q_text
        positives = positive_pairs[qid]
        
        # KATMAN 5: Dense Hard Negatives (FAISS)
        q_emb = model.encode([q_text_e5], normalize_embeddings=True).astype('float32')
        D, I = gpu_index_flat.search(q_emb, 50) # En yakın 50 ürünü getir
        
        dense_negatives = []
        for idx, score in zip(I[0], D[0]):
            cand_iid = corpus_ids[idx]
            if cand_iid not in positives:
                # Dense temizlik (Eğer çok aşırı benzerse muhtemelen etiketlenmemiş pozitiftir)
                if score < 0.95: 
                    dense_negatives.append(cand_iid)
            if len(dense_negatives) >= 2: break
                
        # KATMAN 4: Passage BM25
        tokenized_q = q_text.lower().split()
        cand_scores = bm25.get_scores(tokenized_q)
        top_bm25_indices = np.argsort(cand_scores)[::-1][:50]
        
        bm25_negatives = []
        for idx in top_bm25_indices:
            cand_iid = corpus_ids[idx]
            if cand_iid not in positives and cand_iid not in dense_negatives:
                bm25_negatives.append(cand_iid)
            if len(bm25_negatives) >= 2: break
                
        # Listeye ekle (Label: 0.1)
        for neg in dense_negatives:
            dynamic_negatives.append({
                'term_id': qid, 'item_id': neg, 'query': q_text, 
                'product_text': product_dict[neg], 'label': 0.1, 'type': 'k5_dense_hard'
            })
        for neg in bm25_negatives:
            dynamic_negatives.append({
                'term_id': qid, 'item_id': neg, 'query': q_text, 
                'product_text': product_dict[neg], 'label': 0.1, 'type': 'k4_passage_bm25'
            })
            
    dynamic_df = pd.DataFrame(dynamic_negatives)
    print(f"\nDinamik Negatifler Üretildi: {len(dynamic_df)} adet.")
    
    # ---------------------------------------------------------
    # 3. VERİ SETLERİNİ BİRLEŞTİRME VE ORANLARA BÖLME
    # ---------------------------------------------------------
    print("\nRound 1 verileri ile Dinamik Negatifler birleştiriliyor...")
    master_df = pd.concat([round1_df, dynamic_df], ignore_index=True)
    
    pos_df = master_df[master_df['label'] == 1.0]
    neg_df = master_df[master_df['label'] < 1.0]
    
    print(f"Toplam Pozitif: {len(pos_df)}")
    print(f"Toplam Havuzdaki Negatif: {len(neg_df)}")
    
    def export_ratio(ratio_n, out_path):
        # Her pozitif için ratio_n kadar negatif alacağız
        # Tüm negatif türlerinden dengeli örnekleme yapmaya çalışacağız
        target_neg_count = len(pos_df) * ratio_n
        
        if target_neg_count <= len(neg_df):
            sampled_neg = neg_df.sample(n=target_neg_count, random_state=42)
        else:
            print(f"Uyarı: {ratio_n} oranı için yeterli negatif yok. Hepsi alınıyor.")
            sampled_neg = neg_df.copy()
            
        final_ratio_df = pd.concat([pos_df, sampled_neg]).sample(frac=1, random_state=42).reset_index(drop=True)
        final_ratio_df.to_csv(out_path, index=False)
        print(f"Oran 1:{ratio_n} kaydedildi: {out_path} (Toplam: {len(final_ratio_df)})")
        
    export_ratio(1, paths['out_1_1'])
    export_ratio(2, paths['out_1_2'])
    export_ratio(3, paths['out_1_3'])
    
    print("\nTÜM AŞAMALAR BAŞARIYLA TAMAMLANDI!")

if __name__ == '__main__':
    main()
