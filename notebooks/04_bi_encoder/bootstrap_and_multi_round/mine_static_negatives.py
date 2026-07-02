"""
Kaggle Trendyol 2026 - Adım 4-6 (Round 1): Statik Negatif Madenciliği ve Denoising
Amaç: Round 0 Bootstrap E5 modelini kullanarak statik negatifler üretir.
- Katman 1: Rastgele Kolay (Label: 0.0)
- Katman 2: Yapısal Zıtlık (Label: 0.05, Denoising'te Kategori Filtresi YOK, sadece E5)
- Katman 3: BM25 Hard (Label: 0.05, Denoising'te Kategori Filtresi VAR ve E5)
Üretilen veriler Round 1 eğitim seti olarak kaydedilir.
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
    import rank_bm25
except ImportError:
    print("rank_bm25 kütüphanesi yükleniyor...")
    subprocess.run(["pip", "install", "-q", "rank-bm25"], check=True)
try:
    import sentence_transformers
except ImportError:
    print("sentence-transformers kütüphanesi yükleniyor...")
    subprocess.run(["pip", "install", "-q", "sentence-transformers"], check=True)

from rank_bm25 import BM25Okapi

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
        
        logging.info("BM25 Ters İndeks oluşturuluyor...")
        self.corpus_texts = list(items_df['product_text'])
        self.corpus_ids = list(items_df['item_id'])
        self.tokenized_corpus = [str(doc).lower().split() for doc in self.corpus_texts]
        
        self.inverted_index = defaultdict(list)
        for idx, doc in enumerate(self.tokenized_corpus):
            for word in set(doc):
                self.inverted_index[word].append(idx)
                
        logging.info("BM25 Modeli kuruluyor...")
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def get_katman1_random(self, query_id, positive_iid, n=2):
        pos_top_cat = self.top_category_dict.get(positive_iid, 'unknown')
        positives = self.positive_pairs[query_id]
        other_categories = [c for c in self.items_by_top_category.keys() if c != pos_top_cat and c != 'unknown']
        if not other_categories: other_categories = ['unknown']
            
        negatives = []
        while len(negatives) < n:
            cand_iid = random.choice(self.items_by_top_category[random.choice(other_categories)])
            if cand_iid not in positives and cand_iid not in negatives:
                negatives.append(cand_iid)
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

    def get_katman3_bm25(self, query_id, query_text, positives, n=10):
        tokenized_query = str(query_text).lower().split()
        candidate_indices = set()
        for word in tokenized_query:
            if word in self.inverted_index:
                candidate_indices.update(self.inverted_index[word])
        if not candidate_indices: return []
            
        candidate_indices = list(candidate_indices)
        cand_scores = self.bm25.get_scores(tokenized_query)[candidate_indices]
        top_cand_indices = np.argsort(cand_scores)[::-1][:50]
        
        hard_candidates = []
        for rank_idx in top_cand_indices:
            cand_iid = self.corpus_ids[candidate_indices[rank_idx]]
            if cand_iid not in positives:
                hard_candidates.append(cand_iid)
        return hard_candidates[:n]

    def run_denoising(self, query_text, positive_iid, negative_iids, apply_structural_filter, bootstrap_model):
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
            
        if bootstrap_model is not None and len(filtered_iids) > 0:
            q_text_e5 = "query: " + query_text
            neg_texts_e5 = ["passage: " + self.product_text_dict[nid] for nid in filtered_iids]
            
            import torch
            with torch.no_grad():
                q_emb = bootstrap_model.encode(q_text_e5, convert_to_tensor=True, normalize_embeddings=True)
                neg_embs = bootstrap_model.encode(neg_texts_e5, convert_to_tensor=True, normalize_embeddings=True)
                similarities = torch.matmul(neg_embs, q_emb).cpu().numpy()
                
            for nid, score in zip(filtered_iids, similarities):
                if score < 0.85: # Round 0 E5 ile benzerlik 0.85 altındaysa güvenli negatiftir
                    clean_negatives.append(nid)
        else:
            clean_negatives = filtered_iids
            
        return clean_negatives

def main():
    paths = get_paths()
    print("Preprocessed veriler yükleniyor...")
    items_df = pd.read_csv(paths['items'])
    terms_df = pd.read_csv(paths['terms'])
    train_pos = pd.read_csv(paths['train_pos'])
    
    bootstrap_model = None
    try:
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and os.path.exists(paths['round0_model']):
            print(f"Round 0 Bootstrap Modeli Yükleniyor: {paths['round0_model']}")
            bootstrap_model = SentenceTransformer(paths['round0_model'], device=device)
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
        
    for row in tqdm(list(train_pos.itertuples(index=False)), desc="Statik Negatifler Üretiliyor"):
        qid, iid = row.term_id, row.item_id
        q_text = miner.query_dict[qid]
        
        # Katman 1 (Random) - Structural filter YOK
        k1_negs = miner.get_katman1_random(qid, iid, n=2)
        
        # Katman 2 (Structural) - Structural filter YOK, Sadece E5
        k2_negs = miner.get_katman2_structural(qid, iid, n=3)
        k2_clean = miner.run_denoising(q_text, iid, k2_negs, apply_structural_filter=False, bootstrap_model=bootstrap_model)
        
        # Katman 3 (BM25 Hard) - Structural filter VAR, E5 VAR
        k3_negs = miner.get_katman3_bm25(qid, q_text, miner.positive_pairs[qid], n=8)
        k3_clean = miner.run_denoising(q_text, iid, k3_negs, apply_structural_filter=True, bootstrap_model=bootstrap_model)
        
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
                'product_text': miner.product_text_dict[neg], 'label': 0.05, 'type': 'k3_bm25_hard'
            })
            
    final_df = pd.DataFrame(dataset_rows)
    # Shuffle
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    print(f"\nDosya kaydediliyor: {paths['round1_out']}")
    final_df.to_csv(paths['round1_out'], index=False)
    print(f"Toplam Satır: {len(final_df)} | Pozitif: {len(final_df[final_df['label']==1.0])} | Negatif: {len(final_df[final_df['label']<1.0])}")

if __name__ == '__main__':
    main()
