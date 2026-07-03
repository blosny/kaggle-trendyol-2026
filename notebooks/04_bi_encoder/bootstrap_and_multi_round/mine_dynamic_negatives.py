"""
Kaggle Trendyol 2026 - Adım 7-8 (Round 2): Dinamik Negatif Madenciliği ve Oran Setleri
Amaç: 'bi_encoder-e5-round1' modelini (ve FAISS GPU) kullanarak vektörel uzaydaki en zor 
negatifleri bulmaktır.
- Katman 4: Passage TF-IDF Hard (Label: 0.1)
- Katman 5: Dense Hard Negatives (Label: 0.1)
Üretilen dinamik negatifler ile Round 1 statik negatifleri harmanlanır, 
Ardından model oranlarına göre (1:1, 1:2, 1:3) final veri setleri dışarı aktarılır.
*A100 OPTİMİZASYONU: FAISS toplu arama (batch search) ve TF-IDF ön hesaplama kullanır.*
"""

import os
import sys
import random
import logging
import subprocess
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
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:
    subprocess.run(["pip", "install", "-q", "scikit-learn"], check=True)
    from sklearn.feature_extraction.text import TfidfVectorizer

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
    for row in positives_df.itertuples(index=False):
        positive_pairs[row.term_id].add(row.item_id)
        
    product_dict = dict(zip(items_df['item_id'], items_df['product_text']))
    
    print("Model yükleniyor...")
    device = "cuda"
    model = SentenceTransformer(paths['round1_model'], device=device)
    model.max_seq_length = 384  # OOM'u önlemek için
    
    # ---------------------------------------------------------
    # 1. FAISS DENSE INDEX OLUŞTURMA (Katman 5 için)
    # ---------------------------------------------------------
    print("\n[KATMAN 5] Tüm Ürünlerin Dense Embeddingleri Çıkarılıyor (FAISS)...")
    corpus_texts = ["passage: " + str(p) for p in items_df['product_text']]
    corpus_ids = list(items_df['item_id'])
    
    # Batch halinde ürünleri vektörize edelim
    import torch
    with torch.no_grad():
        with torch.autocast(device_type="cuda"):
            corpus_embeddings = model.encode(corpus_texts, batch_size=1024, show_progress_bar=True, normalize_embeddings=True)
    
    dim = corpus_embeddings.shape[1]
    # L2 normalize edilmiş embeddinglerde Inner Product = Cosine Similarity
    faiss_index = faiss.IndexFlatIP(dim)
    res = faiss.StandardGpuResources()
    gpu_index_flat = faiss.index_cpu_to_gpu(res, 0, faiss_index)
    gpu_index_flat.add(corpus_embeddings.astype('float32'))
    print(f"FAISS İndeksi hazır. Toplam ürün: {gpu_index_flat.ntotal}")

    # ---------------------------------------------------------
    # 2. TF-IDF ILE PASSAGE SEARCH (Katman 4 için)
    # ---------------------------------------------------------
    print("\n[KATMAN 4] TF-IDF İndeksi oluşturuluyor...")
    vectorizer = TfidfVectorizer(lowercase=True)
    tfidf_matrix = vectorizer.fit_transform(items_df['product_text'])
    
    unique_queries = positives_df[['term_id', 'query']].drop_duplicates().reset_index(drop=True)
    
    print("Tüm benzersiz sorgular için TF-IDF skorları önceden hesaplanıyor...")
    unique_term_ids = unique_queries['term_id'].tolist()
    unique_q_texts = unique_queries['query'].astype(str).tolist()
    
    q_matrix = vectorizer.transform(unique_q_texts)
    query_top_candidates = {}
    
    batch_size = 1000
    for i in tqdm(range(0, q_matrix.shape[0], batch_size), desc="TF-IDF Ön Hesaplama"):
        q_batch = q_matrix[i:i+batch_size]
        scores = q_batch.dot(tfidf_matrix.T).toarray()
        for j in range(scores.shape[0]):
            row_scores = scores[j]
            k = min(50, len(row_scores))
            top_indices = np.argpartition(row_scores, -k)[-k:]
            top_indices = top_indices[np.argsort(row_scores[top_indices])[::-1]]
            query_top_candidates[unique_term_ids[i+j]] = [corpus_ids[idx] for idx in top_indices if row_scores[idx] > 0]

    # ---------------------------------------------------------
    # 3. DENSE BATCH SEARCH
    # ---------------------------------------------------------
    print("\nTüm sorgular tek seferde matris olarak encode ediliyor...")
    q_texts_e5 = ["query: " + str(q) for q in unique_q_texts]
    with torch.no_grad():
        with torch.autocast(device_type="cuda"):
            query_embeddings = model.encode(q_texts_e5, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
        
    print("FAISS GPU üzerinden toplu arama yapılıyor...")
    D, I = gpu_index_flat.search(query_embeddings.astype('float32'), 50)
    print("FAISS Toplu Arama tamamlandı!")
    
    # ---------------------------------------------------------
    # 4. DINAMIK NEGATIFLERIN BIRLESTIRILMESI (O(1) LOOP)
    # ---------------------------------------------------------
    print("\nDinamik Negatifler süzülüyor...")
    dynamic_negatives = []
    
    for idx_q, row in tqdm(enumerate(unique_queries.itertuples()), total=len(unique_queries), desc="Sorgu Bazlı Birleştirme"):
        qid = row.term_id
        q_text = row.query
        positives = positive_pairs[qid]
        
        # Dense Hard (FAISS)
        dense_negatives = []
        for cand_idx, score in zip(I[idx_q], D[idx_q]):
            cand_iid = corpus_ids[cand_idx]
            if cand_iid not in positives:
                if score < 0.95:  # Gizli pozitif koruması
                    dense_negatives.append(cand_iid)
            if len(dense_negatives) >= 2:
                break
                
        # TF-IDF Hard
        tfidf_negatives = []
        cands_tfidf = query_top_candidates.get(qid, [])
        for cand_iid in cands_tfidf:
            if cand_iid not in positives and cand_iid not in dense_negatives:
                tfidf_negatives.append(cand_iid)
            if len(tfidf_negatives) >= 2:
                break
                
        for neg in dense_negatives:
            dynamic_negatives.append({
                'term_id': qid, 'item_id': neg, 'query': q_text, 
                'product_text': product_dict[neg], 'label': 0.1, 'type': 'k5_dense_hard'
            })
        for neg in tfidf_negatives:
            dynamic_negatives.append({
                'term_id': qid, 'item_id': neg, 'query': q_text, 
                'product_text': product_dict[neg], 'label': 0.1, 'type': 'k4_passage_tfidf'
            })
            
    dynamic_df = pd.DataFrame(dynamic_negatives)
    print(f"\nDinamik Negatifler Üretildi: {len(dynamic_df)} adet.")
    
    # ---------------------------------------------------------
    # 5. VERİ SETLERİNİ BİRLEŞTİRME VE ORANLARA BÖLME
    # ---------------------------------------------------------
    print("\nRound 1 verileri ile Dinamik Negatifler birleştiriliyor...")
    master_df = pd.concat([round1_df, dynamic_df], ignore_index=True)
    
    pos_df = master_df[master_df['label'] == 1.0]
    neg_df = master_df[master_df['label'] < 1.0]
    
    print(f"Toplam Pozitif: {len(pos_df)}")
    print(f"Toplam Havuzdaki Negatif: {len(neg_df)}")
    
    def export_ratio(ratio_n, out_path):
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
