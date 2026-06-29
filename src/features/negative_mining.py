import pandas as pd
import numpy as np
import logging
import random
from tqdm import tqdm
from rank_bm25 import BM25Okapi

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class NegativeMiner:
    def __init__(self, train_pairs: pd.DataFrame, terms: pd.DataFrame, items: pd.DataFrame):
        self.train_pairs = train_pairs
        self.terms = terms
        self.items = items
        
        # Hızlı sorgulama için dict'ler
        logging.info("Arama sözlükleri oluşturuluyor...")
        self.query_dict = dict(zip(terms['term_id'], terms['query']))
        
        # Product Text yoksa title kullanalım (fallback)
        text_col = 'product_text' if 'product_text' in items.columns else 'title'
        self.item_text_dict = dict(zip(items['item_id'], items[text_col]))
        
        # Hangi sorguda hangi ürünlerin "Gerçekte Pozitif (1)" olduğunu tutalım
        self.positive_pairs = {}
        for _, row in train_pairs.iterrows():
            tid = row['term_id']
            iid = row['item_id']
            if tid not in self.positive_pairs:
                self.positive_pairs[tid] = set()
            self.positive_pairs[tid].add(iid)
            
        # BM25 Modeli için Corpus hazırlığı
        logging.info("BM25 Corpus hazırlığı yapılıyor (Bu işlem büyük verilerde biraz vakit alabilir)...")
        # Bellek dostu olması için sadece product text (veya title) tokenlaştırılıyor
        self.item_ids_list = list(self.item_text_dict.keys())
        self.corpus_texts = list(self.item_text_dict.values())
        
    def build_bm25(self):
        """BM25 modelini kurar"""
        logging.info("BM25 Tokenizasyonu başlatıldı...")
        # Basit boşluk (whitespace) tokenizasyonu - Türkçe için daha gelişmiş yapılabilir (örn: nltk)
        tokenized_corpus = [str(doc).lower().split() for doc in self.corpus_texts]
        logging.info("BM25 Modeli oluşturuluyor...")
        self.bm25 = BM25Okapi(tokenized_corpus)
        logging.info("BM25 Modeli hazır!")
        
    def get_hard_negatives(self, query_id, query_text, top_n=50, num_negatives=3):
        """
        Belirli bir sorgu için BM25'ten en yüksek skor alan, 
        ancak eğitim setinde pozitif OLMAYAN rastgele n adet ürünü getirir.
        """
        tokenized_query = str(query_text).lower().split()
        
        # BM25 Skorlarını al ve en iyi N ürünü getir
        doc_scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(doc_scores)[::-1][:top_n]
        
        hard_negatives = []
        positives_for_query = self.positive_pairs.get(query_id, set())
        
        for idx in top_indices:
            candidate_item_id = self.item_ids_list[idx]
            # Eğer bu ürün zaten pozitifse atla!
            if candidate_item_id not in positives_for_query:
                hard_negatives.append(candidate_item_id)
                
            if len(hard_negatives) >= num_negatives * 3: 
                break
                
        # Bulunan hard_negatives arasından num_negatives kadar rastgele seç
        if len(hard_negatives) > 0:
            return random.sample(hard_negatives, min(num_negatives, len(hard_negatives)))
        return []

    def get_easy_negatives(self, query_id, num_negatives=2):
        """Tamamen rastgele negatifler getirir (Easy Negatives)"""
        easy_negatives = []
        positives_for_query = self.positive_pairs.get(query_id, set())
        
        while len(easy_negatives) < num_negatives:
            candidate_item_id = random.choice(self.item_ids_list)
            if candidate_item_id not in positives_for_query and candidate_item_id not in easy_negatives:
                easy_negatives.append(candidate_item_id)
                
        return easy_negatives

    def generate_negative_dataset(self, hard_neg_per_query=3, easy_neg_per_query=1):
        """
        Eğitim seti için her pozitif eşleşmenin yanına
        (Hard Negatives + Easy Negatives) olacak şekilde label=0 satırları ekler.
        Ayrıca Colab'da kolaylık olması için metinleri (query, product_text) de dahil eder.
        """
        logging.info("Negatif veri seti oluşturuluyor...")
        new_rows = []
        
        # Mevcut pozitifleri ekle
        for _, row in self.train_pairs.iterrows():
            q_id = row['term_id']
            i_id = row['item_id']
            new_rows.append({
                'term_id': q_id,
                'item_id': i_id,
                'query': self.query_dict.get(q_id, ""),
                'product_text': self.item_text_dict.get(i_id, ""),
                'label': 1
            })
            
        # Tqdm ile ilerleme çubuğu göstererek her query için negatif bulalım
        unique_queries = list(self.positive_pairs.keys())
        
        for q_id in tqdm(unique_queries, desc="Query'ler için Negatif Aranıyor"):
            q_text = self.query_dict.get(q_id, "")
            
            # Hard Negatives
            h_negs = self.get_hard_negatives(q_id, q_text, top_n=100, num_negatives=hard_neg_per_query)
            for hn in h_negs:
                new_rows.append({
                    'term_id': q_id, 
                    'item_id': hn, 
                    'query': q_text,
                    'product_text': self.item_text_dict.get(hn, ""),
                    'label': 0
                })
                
            # Easy Negatives
            e_negs = self.get_easy_negatives(q_id, num_negatives=easy_neg_per_query)
            for en in e_negs:
                new_rows.append({
                    'term_id': q_id, 
                    'item_id': en, 
                    'query': q_text,
                    'product_text': self.item_text_dict.get(en, ""),
                    'label': 0
                })
                
        df_new = pd.DataFrame(new_rows)
        # Karıştır (Shuffle)
        df_new = df_new.sample(frac=1).reset_index(drop=True)
        return df_new
