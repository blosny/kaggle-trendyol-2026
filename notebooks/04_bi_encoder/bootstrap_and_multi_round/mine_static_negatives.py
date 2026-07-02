"""
Kaggle Trendyol 2026 - Adım 4-6 (Round 1): Statik Negatif Madenciliği ve Denoising
Amaç: Round 0 Bootstrap E5 modelini kullanarak statik negatifler üretir.
- Katman 1: Rastgele Kolay (Label: 0.0)
- Katman 2: Yapısal Zıtlık (Label: 0.05, Denoising'te Kategori Filtresi YOK, sadece E5)
- Katman 3: TF-IDF Hard (Label: 0.05, Denoising'te Kategori Filtresi VAR ve E5)
Üretilen veriler Round 1 eğitim seti olarak kaydedilir.
*A100 GPU OPTİMİZASYONU: Döngü içi forward pass ve BM25 yerine Pre-encoding ve TF-IDF Matris Çarpımı kullanır.*
"""

import os
import sys
import random
import logging
import subprocess
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict, OrderedDict

try:
    import sentence_transformers
except ImportError:
    print("sentence-transformers kütüphanesi yükleniyor...")
    subprocess.run(["pip", "install", "-q", "sentence-transformers"], check=True)

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:
    subprocess.run(["pip", "install", "-q", "scikit-learn"], check=True)
    from sklearn.feature_extraction.text import TfidfVectorizer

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
        'train_pos': os.path.join(data_dir, 'train_positives.csv'),
        'items': os.path.join(data_dir, 'items_preprocessed.csv'),
        'terms': os.path.join(data_dir, 'terms.csv'),
        'round0_model': os.path.join(model_dir, 'bi_encoder-e5-bootstrap-round0'),
        'round1_out': os.path.join(data_dir, 'train_round1_with_negatives.csv')
    }

class StaticNegativeMiner:
    def __init__(self, items_df, terms_df, positive_pairs_df):
        self.items_df = items_df
        
        self.query_dict = dict(zip(terms_df['term_id'], terms_df['query']))
        self.product_text_dict = dict(zip(items_df['item_id'], items_df['product_text']))
        self.gender_dict = dict(zip(items_df['item_id'], items_df['gender']))
        self.age_dict = dict(zip(items_df['item_id'], items_df['age_group']))
        self.category_dict = dict(zip(items_df['item_id'], items_df['category'].fillna('unknown')))
        
        self.top_category_dict = {}
        for iid, cat in self.category_dict.items():
            self.top_category_dict[iid] = cat.split('/')[0] if cat != 'unknown' else 'unknown'
            
        self.positive_pairs = defaultdict(set)
        for _, row in positive_pairs_df.iterrows():
            self.positive_pairs[row['term_id']].add(row['item_id'])
            
        logging.info("Yapısal gruplamalar hazırlanıyor...")
        self.items_by_gender = defaultdict(list)
        self.items_by_age = defaultdict(list)
        self.items_by_top_category = defaultdict(list)
        
        for idx, row in items_df.iterrows():
            iid = row['item_id']
            self.items_by_gender[row['gender']].append(iid)
            self.items_by_age[row['age_group']].append(iid)
            self.items_by_top_category[self.top_category_dict[iid]].append(iid)
            
        self.item_ids = list(items_df['item_id'].unique())
        
        # --- OPTİMİZASYON: BM25 YERİNE TF-IDF ---
        logging.info("TF-IDF İndeksi oluşturuluyor (BM25'ten 1000 kat daha hızlı)...")
        self.corpus_texts = list(items_df['product_text'])
        self.corpus_ids = list(items_df['item_id'])
        
        self.vectorizer = TfidfVectorizer(lowercase=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus_texts)
        
        logging.info("Tüm benzersiz sorgular için TF-IDF en iyi adayları önceden hesaplanıyor...")
        unique_term_ids = list(self.query_dict.keys())
        unique_q_texts = [self.query_dict[qid] for qid in unique_term_ids]
        
        q_matrix = self.vectorizer.transform(unique_q_texts)
        self.query_top_candidates = {}
        
        for i in tqdm(range(q_matrix.shape[0]), desc="TF-IDF Ön Hesaplama"):
            score_row = q_matrix.getrow(i).dot(self.tfidf_matrix.T).tocsr()
            if score_row.nnz == 0:
                self.query_top_candidates[unique_term_ids[i]] = []
                continue

            values = score_row.data
            indices = score_row.indices
            k = min(50, len(values))
            top_local = np.argpartition(values, -k)[-k:]
            top_sorted = top_local[np.argsort(values[top_local])[::-1]]
            self.query_top_candidates[unique_term_ids[i]] = [
                self.corpus_ids[indices[idx]]
                for idx in top_sorted
                if values[idx] > 0
            ]
        # ----------------------------------------

    def get_katman1_random(self, query_id, positive_iid, n=2):
        pos_top_cat = self.top_category_dict.get(positive_iid, 'unknown')
        positives = self.positive_pairs[query_id]
        other_categories = [
            c for c in self.items_by_top_category.keys()
            if c != pos_top_cat and c != 'unknown' and len(self.items_by_top_category[c]) > 0
        ]
        if not other_categories and len(self.items_by_top_category.get('unknown', [])) > 0:
            other_categories = ['unknown']
            
        negatives = []
        attempts = 0
        max_attempts = max(100, n * 50)
        while len(negatives) < n and attempts < max_attempts:
            attempts += 1
            if not other_categories:
                break
            pool = self.items_by_top_category[random.choice(other_categories)]
            if len(pool) == 0:
                continue
            cand_iid = random.choice(pool)
            if cand_iid not in positives and cand_iid not in negatives:
                negatives.append(cand_iid)
        if len(negatives) < n:
            fallback_pool = [iid for iid in self.item_ids if iid not in positives and iid not in negatives]
            if fallback_pool:
                negatives.extend(random.sample(fallback_pool, min(n - len(negatives), len(fallback_pool))))
        return negatives

    def get_katman2_structural(self, query_id, positive_iid, n=2):
        pos_gender = self.gender_dict.get(positive_iid, 'unknown')
        pos_age = self.age_dict.get(positive_iid, 'unknown')
        pos_cat = self.category_dict.get(positive_iid, 'unknown')
        pos_top_cat = self.top_category_dict.get(positive_iid, 'unknown')
        
        positives = self.positive_pairs[query_id]
        negatives = []
        
        if pos_gender == 'erkek' and len(self.items_by_gender['kadın']) > 0:
            for _ in range(15):
                cand = random.choice(self.items_by_gender['kadın'])
                if cand not in positives and cand not in negatives:
                    negatives.append(cand); break
        elif pos_gender == 'kadın' and len(self.items_by_gender['erkek']) > 0:
            for _ in range(15):
                cand = random.choice(self.items_by_gender['erkek'])
                if cand not in positives and cand not in negatives:
                    negatives.append(cand); break
                    
        if len(negatives) < n and pos_age == 'bebek' and len(self.items_by_age['yetişkin']) > 0:
            for _ in range(15):
                cand = random.choice(self.items_by_age['yetişkin'])
                if cand not in positives and cand not in negatives:
                    negatives.append(cand); break
                    
        if len(negatives) < n and pos_top_cat != 'unknown':
            for _ in range(30):
                cand = random.choice(self.items_by_top_category[pos_top_cat])
                cand_cat = self.category_dict.get(cand, 'unknown')
                if cand_cat != pos_cat and cand not in positives and cand not in negatives:
                    negatives.append(cand)
                    if len(negatives) >= n: break
                        
        if len(negatives) < n:
            negatives.extend(self.get_katman1_random(query_id, positive_iid, n - len(negatives)))
        return negatives[:n]

    def get_katman3_hard(self, query_id, positives, n=10):
        # O(1) Sözlük araması ile saniyesinde sonuç!
        cands = self.query_top_candidates.get(query_id, [])
        hard_candidates = []
        for cand_iid in cands:
            if cand_iid not in positives:
                hard_candidates.append(cand_iid)
                if len(hard_candidates) >= n:
                    break
        return hard_candidates

    def run_denoising(
        self,
        query_id,
        positive_iid,
        negative_iids,
        apply_structural_filter,
        query_embs_dict,
        item_embs_dict,
        embedding_model=None
    ):
        clean_negatives = []
        pos_gender = self.gender_dict.get(positive_iid, 'unknown')
        pos_age = self.age_dict.get(positive_iid, 'unknown')
        pos_cat = self.category_dict.get(positive_iid, 'unknown')
        
        filtered_iids = []
        for neg_iid in negative_iids:
            if apply_structural_filter:
                neg_gender = self.gender_dict.get(neg_iid, 'unknown')
                neg_age = self.age_dict.get(neg_iid, 'unknown')
                neg_cat = self.category_dict.get(neg_iid, 'unknown')
                if neg_gender == pos_gender and neg_age == pos_age and neg_cat == pos_cat and pos_gender != 'unknown':
                    continue # Birebir yapısal eşleşme gizli pozitif kabul edilir
            filtered_iids.append(neg_iid)
            
        if query_embs_dict and len(filtered_iids) > 0:
            q_emb = query_embs_dict.get(query_id)
            if q_emb is not None:
                missing_iids = [nid for nid in filtered_iids if nid not in item_embs_dict]
                if embedding_model is not None and len(missing_iids) > 0:
                    texts = ["passage: " + str(self.product_text_dict.get(nid, "")) for nid in missing_iids]
                    embs = embedding_model.encode(
                        texts,
                        batch_size=256,
                        normalize_embeddings=True,
                        show_progress_bar=False
                    )
                    for nid, emb in zip(missing_iids, embs):
                        item_embs_dict[nid] = emb.astype('float32')
                    max_cache_size = 100_000
                    while len(item_embs_dict) > max_cache_size:
                        item_embs_dict.popitem(last=False)

                for nid in filtered_iids:
                    n_emb = item_embs_dict.get(nid)
                    if n_emb is not None:
                        score = np.dot(q_emb, n_emb)
                        if score < 0.85: # Güvenli negatif sınırı
                            clean_negatives.append(nid)
                    else:
                        clean_negatives.append(nid)
            else:
                clean_negatives = filtered_iids
        else:
            clean_negatives = filtered_iids
            
        return clean_negatives

def main():
    paths = get_paths()
    print("Preprocessed veriler yükleniyor...")
    items_df = pd.read_csv(paths['items'])
    terms_df = pd.read_csv(paths['terms'])
    train_pos = pd.read_csv(paths['train_pos'])
    
    query_embs_dict = {}
    item_embs_dict = OrderedDict()
    bootstrap_model = None
    
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and os.path.exists(paths['round0_model']):
            print(f"Round 0 Bootstrap Modeli Yükleniyor: {paths['round0_model']}")
            bootstrap_model = SentenceTransformer(paths['round0_model'], device=device)
            
            print("\n[A100 GPU AKTİF] Tüm Sorgular Pre-encoding ile Vektörize Ediliyor...")
            unique_term_ids = train_pos['term_id'].unique()
            query_dict_local = dict(zip(terms_df['term_id'], terms_df['query']))
            q_texts = ["query: " + str(query_dict_local[qid]) for qid in unique_term_ids]
            
            q_embs = bootstrap_model.encode(q_texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
            for qid, emb in zip(unique_term_ids, q_embs):
                query_embs_dict[qid] = emb.astype('float32')
                
            print("Sorgu embeddingleri hazır. Ürün embeddingleri denoising sırasında parça parça üretilecek.\n")
            
        else:
            print("Uyarı: CUDA yok veya Round 0 modeli bulunamadı. Denoising vektörel filtresi atlanıyor.")
    except Exception as e:
        print(f"Model yükleme hatası: {e}")
        
    miner = StaticNegativeMiner(items_df, terms_df, train_pos)
    
    dataset_rows = []
    print("\n[TRAIN] Round 1 Statik Negatif Madenciliği Başlıyor...")
    
    for _, row in train_pos.iterrows():
        qid, iid = row['term_id'], row['item_id']
        dataset_rows.append({
            'term_id': qid, 'item_id': iid,
            'query': miner.query_dict[qid], 'product_text': miner.product_text_dict[iid],
            'label': 1.0, 'type': 'positive'
        })
        
    for row in tqdm(list(train_pos.itertuples(index=False)), desc="Statik Negatifler Üretiliyor (Milisaniye Hızıyla)"):
        qid, iid = row.term_id, row.item_id
        q_text = miner.query_dict[qid]
        
        # Katman 1 (Random)
        k1_negs = miner.get_katman1_random(qid, iid, n=2)
        
        # Katman 2 (Structural)
        k2_negs = miner.get_katman2_structural(qid, iid, n=3)
        k2_clean = miner.run_denoising(
            qid, iid, k2_negs, apply_structural_filter=False,
            query_embs_dict=query_embs_dict, item_embs_dict=item_embs_dict,
            embedding_model=bootstrap_model
        )
        
        # Katman 3 (TF-IDF Hard)
        k3_negs = miner.get_katman3_hard(qid, miner.positive_pairs[qid], n=8)
        k3_clean = miner.run_denoising(
            qid, iid, k3_negs, apply_structural_filter=True,
            query_embs_dict=query_embs_dict, item_embs_dict=item_embs_dict,
            embedding_model=bootstrap_model
        )
        
        for neg in k1_negs[:1]:
            dataset_rows.append({
                'term_id': qid, 'item_id': neg, 'query': q_text, 
                'product_text': miner.product_text_dict[neg], 'label': 0.0, 'type': 'k1_random'
            })
            
        for neg in k2_clean[:2]:
            dataset_rows.append({
                'term_id': qid, 'item_id': neg, 'query': q_text, 
                'product_text': miner.product_text_dict[neg], 'label': 0.05, 'type': 'k2_structural'
            })
            
        for neg in k3_clean[:3]:
            dataset_rows.append({
                'term_id': qid, 'item_id': neg, 'query': q_text, 
                'product_text': miner.product_text_dict[neg], 'label': 0.05, 'type': 'k3_tfidf_hard'
            })
            
    final_df = pd.DataFrame(dataset_rows)
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    if bootstrap_model is not None:
        del bootstrap_model
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    
    print(f"\nDosya kaydediliyor: {paths['round1_out']}")
    final_df.to_csv(paths['round1_out'], index=False)
    print(f"Toplam Satır: {len(final_df)} | Pozitif: {len(final_df[final_df['label']==1.0])} | Negatif: {len(final_df[final_df['label']<1.0])}")

if __name__ == '__main__':
    main()
