import nbformat as nbf
import os

def create_colab_notebook():
    nb = nbf.v4.new_notebook()
    
    # 1. Başlık ve Kurulum
    cell_1 = nbf.v4.new_markdown_cell("""# 🚀 Trendyol 2026 Bi-Encoder Eğitim Pipeline (Colab Pro)
Bu notebook:
1. Google Drive'ı bağlar.
2. Verileri ön işler (Data Preprocessing).
3. Negatif Örnekler (Hard/Easy Negatives) üretir.
4. `Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0` modelini eğitip kaydeder.

**ÖNEMLİ:** Lütfen çalışma zamanı türünün (Runtime Type) **T4 GPU** veya **A100 GPU** olduğundan emin olun.""")

    cell_2 = nbf.v4.new_code_cell("""# Gerekli Kütüphanelerin Kurulumu
!pip install -q sentence-transformers rank-bm25 pandas tqdm""")

    # 2. Drive Bağlantısı
    cell_3 = nbf.v4.new_markdown_cell("""## 1. Google Drive Bağlantısı ve Yolların Ayarlanması
Kaggle'dan indirdiğiniz verileri Google Drive'ınızda `kaggle-trendyol-2026/data/` adlı bir klasöre yüklediğinizi varsayıyoruz.""")

    cell_4 = nbf.v4.new_code_cell("""from google.colab import drive
import os

# Drive'ı bağla
drive.mount('/content/drive')

# VERİ KLASÖRÜ YOLU (Eğer Drive'ınızda klasör ismi farklıysa burayı değiştirin!)
DATA_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
MODEL_SAVE_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/models/bi-encoder-v1'

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
print(f"Data dizini: {DATA_DIR}")""")

    # 3. Preprocessing Class
    cell_5 = nbf.v4.new_markdown_cell("""## 2. Veri Ön İşleme (Data Preprocessing) Sınıfı""")
    cell_6 = nbf.v4.new_code_cell("""import pandas as pd
import re

class DataPreprocessor:
    def __init__(self, data_dir):
        self.data_dir = data_dir
        
    def load_data(self):
        print("Veriler yükleniyor...")
        self.items = pd.read_csv(f"{self.data_dir}/items.csv")
        self.terms = pd.read_csv(f"{self.data_dir}/terms.csv")
        self.train = pd.read_csv(f"{self.data_dir}/training_pairs.csv")
        print(f"Yüklendi: {len(self.items)} ürün, {len(self.train)} eğitim verisi.")
        return self.items, self.terms, self.train

    def preprocess_items(self):
        print("Ürün metinleri (Product Text) birleştiriliyor...")
        df = self.items.copy()
        
        # Marka Düzeltme
        df['brand'] = df['brand'].fillna('Bilinmeyen Marka')
        
        # Gender ve Age düzeltme
        def fix_gender(row):
            if row['gender'] == 'unknown':
                t = str(row['title']).lower()
                if re.search(r'\\b(kadın|kadin|kız|bayan)\\b', t): return 'kadın'
                elif re.search(r'\\b(erkek)\\b', t): return 'erkek'
                elif re.search(r'\\b(unisex)\\b', t): return 'unisex'
            return row['gender']
            
        def fix_age(row):
            if row['age_group'] == 'unknown':
                t = str(row['title']).lower()
                if re.search(r'\\b(bebek|baby)\\b', t): return 'bebek'
                elif re.search(r'\\b(çocuk|kız|erkek çocuk)\\b', t): return 'çocuk'
                elif re.search(r'\\b(yetişkin|kadın|erkek|kadin|bayan)\\b', t): return 'yetişkin'
            return row['age_group']
            
        df['gender'] = df.apply(fix_gender, axis=1)
        df['age_group'] = df.apply(fix_age, axis=1)
        
        def create_text(row):
            parts = []
            if row['brand'] != 'Bilinmeyen Marka': parts.append(str(row['brand']))
            parts.append(str(row['title']))
            cat = str(row['category']).replace('/', ' > ')
            parts.append(f"[{cat}]")
            
            demo = [d for d in [row['gender'], row['age_group']] if d != 'unknown']
            if demo: parts.append(f"({' - '.join(demo)})")
                
            if pd.notna(row['attributes']) and str(row['attributes']) != 'unknown':
                parts.append(str(row['attributes']).replace(':,', ':'))
            return " ".join(parts)

        df['product_text'] = df.apply(create_text, axis=1)
        self.items = df
        return df

preprocessor = DataPreprocessor(DATA_DIR)
preprocessor.load_data()
items_df = preprocessor.preprocess_items()
terms_df = preprocessor.terms
train_pairs_df = preprocessor.train
""")

    # 4. Negative Mining
    cell_7 = nbf.v4.new_markdown_cell("""## 3. Negatif Örnekleme (Hard ve Easy Negatives)""")
    cell_8 = nbf.v4.new_code_cell("""import numpy as np
import random
from tqdm.auto import tqdm
from rank_bm25 import BM25Okapi

class NegativeMiner:
    def __init__(self, train_pairs, terms, items):
        self.train_pairs = train_pairs
        self.query_dict = dict(zip(terms['term_id'], terms['query']))
        self.item_text_dict = dict(zip(items['item_id'], items['product_text']))
        
        self.positive_pairs = {}
        for _, row in train_pairs.iterrows():
            self.positive_pairs.setdefault(row['term_id'], set()).add(row['item_id'])
            
        self.item_ids_list = list(self.item_text_dict.keys())
        self.corpus_texts = list(self.item_text_dict.values())
        
    def build_bm25(self):
        print("BM25 Modeli Kuruluyor (1 Milyon ürün olduğu için ~1 dk sürebilir)...")
        tokenized_corpus = [str(doc).lower().split() for doc in self.corpus_texts]
        self.bm25 = BM25Okapi(tokenized_corpus)
        print("BM25 Modeli Hazır!")
        
    def get_hard_negatives(self, query_id, query_text, num_negatives=3):
        tokenized_query = str(query_text).lower().split()
        doc_scores = self.bm25.get_scores(tokenized_query)
        top_indices = np.argsort(doc_scores)[::-1][:100]
        
        hard_negs = []
        positives = self.positive_pairs.get(query_id, set())
        for idx in top_indices:
            cid = self.item_ids_list[idx]
            if cid not in positives:
                hard_negs.append(cid)
            if len(hard_negs) >= num_negatives * 3: break
                
        return random.sample(hard_negs, min(num_negatives, len(hard_negs))) if hard_negs else []

    def get_easy_negatives(self, query_id, num_negatives=1):
        easy_negs = []
        positives = self.positive_pairs.get(query_id, set())
        while len(easy_negs) < num_negatives:
            cid = random.choice(self.item_ids_list)
            if cid not in positives and cid not in easy_negs:
                easy_negs.append(cid)
        return easy_negs

    def generate_dataset(self, hard_neg=2, easy_neg=1):
        new_rows = []
        for _, row in self.train_pairs.iterrows():
            new_rows.append({'term_id': row['term_id'], 'item_id': row['item_id'], 'label': 1})
            
        unique_queries = list(self.positive_pairs.keys())
        for q_id in tqdm(unique_queries, desc="Negatif Üretiliyor"):
            q_text = self.query_dict.get(q_id, "")
            
            for hn in self.get_hard_negatives(q_id, q_text, hard_neg):
                new_rows.append({'term_id': q_id, 'item_id': hn, 'label': 0})
            for en in self.get_easy_negatives(q_id, easy_neg):
                new_rows.append({'term_id': q_id, 'item_id': en, 'label': 0})
                
        df = pd.DataFrame(new_rows).sample(frac=1).reset_index(drop=True)
        return df

miner = NegativeMiner(train_pairs_df, terms_df, items_df)
miner.build_bm25()

# EĞİTİM İÇİN KISITLAMA: GPU'da Hızlı test için ilk etapta 50.000 veri ile deneyebilirsiniz. 
# Tam eğitim için tüm query'leri kullanın.
train_df_with_negs = miner.generate_dataset(hard_neg=2, easy_neg=1)
print(f"Toplam Eğitim Verisi: {len(train_df_with_negs)}")""")

    # 5. Bi-Encoder Training
    cell_9 = nbf.v4.new_markdown_cell("""## 4. Bi-Encoder Model Eğitimi (Sentence Transformers)
`Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0` modelini `MultipleNegativesRankingLoss` ile eğiteceğiz.""")

    cell_10 = nbf.v4.new_code_cell("""from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# 1. Dataset'i SentenceTransformers Formatına Çevirme
print("Eğitim örnekleri hazırlanıyor...")
train_examples = []
# İhtiyacımız olan sözlükler (Hızlı erişim için)
query_dict = dict(zip(terms_df['term_id'], terms_df['query']))
item_dict = dict(zip(items_df['item_id'], items_df['product_text']))

for _, row in tqdm(train_df_with_negs.iterrows(), total=len(train_df_with_negs)):
    # SADECE POZİTİF (label=1) olanları MultipleNegativesRankingLoss için InputExample formatında vereceğiz.
    # MNRL loss, kendi içindeki batch'leri negatif kabul eder! O yüzden sadece pozitifleri koymak en doğrusudur.
    # Not: Hard negatifleri desteklemek için ContrastiveLoss veya CachedMultipleNegatives kullanılabilir. 
    # Ancak SimCSE ve ANCE standartlarında MNRL çok etkilidir.
    if row['label'] == 1:
        q_text = str(query_dict[row['term_id']])
        p_text = str(item_dict[row['item_id']])
        train_examples.append(InputExample(texts=[q_text, p_text]))

print(f"Toplam Pozitif Örnek (Multiple Negatives için): {len(train_examples)}")

# 2. DataLoader
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=256) # T4/A100 RAM durumuna göre batch size artırılabilir (örn: 512, 1024)

# 3. Model Yükleme
print("Trendyol Embedding modeli indiriliyor...")
model = SentenceTransformer('Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0')

# 4. Loss Fonksiyonu (SimCSE ve benzeri yapılardaki en güçlü loss)
train_loss = losses.MultipleNegativesRankingLoss(model)

# 5. Eğitim
print("Eğitim Başlıyor! 🚀")
model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=1,
    warmup_steps=1000,
    output_path=MODEL_SAVE_DIR,
    show_progress_bar=True
)

print(f"Eğitim tamamlandı. Model Drive'a kaydedildi: {MODEL_SAVE_DIR}")""")

    nb['cells'] = [cell_1, cell_2, cell_3, cell_4, cell_5, cell_6, cell_7, cell_8, cell_9, cell_10]
    
    os.makedirs('notebooks/03_modeling', exist_ok=True)
    with open('notebooks/03_modeling/colab_end_to_end_pipeline.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
        
    print("Notebook başarıyla oluşturuldu.")

if __name__ == '__main__':
    create_colab_notebook()
