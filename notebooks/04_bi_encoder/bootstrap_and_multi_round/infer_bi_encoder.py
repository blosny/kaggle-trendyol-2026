"""
Kaggle Trendyol 2026 - Bi-Encoder Inference Script
Amaç: En iyi modelimiz 'bi_encoder-e5-ratio-1-3' ile 'submission_pairs.csv'
dosyasını hızlıca puanlar ve Kaggle submission formatında tahmin üretir.
*A100 OPTİMİZASYONU: Benzersiz sorgu ve ürünleri pre-encode eder ve dot product yapar.*
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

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
        'sub_pairs': os.path.join(data_dir, 'submission_pairs.csv'),
        'items': os.path.join(data_dir, 'items_preprocessed.csv'),
        'terms': os.path.join(data_dir, 'terms.csv'),
        'model_path': os.path.join(model_dir, 'bi_encoder-e5-ratio-1-3'),
        'scores_out': os.path.join(data_dir, 'submission_raw_scores.csv'),
        'sub_out': os.path.join(data_dir, 'submission_e5_ratio_1_3.csv')
    }

def main():
    paths = get_paths()
    
    print("Veri setleri yükleniyor...")
    if not os.path.exists(paths['sub_pairs']):
        print(f"Hata: {paths['sub_pairs']} bulunamadı!")
        sys.exit(1)
        
    sub_df = pd.read_csv(paths['sub_pairs'])
    items_df = pd.read_csv(paths['items'])
    terms_df = pd.read_csv(paths['terms'])
    
    print(f"Toplam Test Çifti: {len(sub_df)}")
    
    # Model Yükleme
    print("Model yükleniyor...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(paths['model_path'], device=device)
    model.max_seq_length = 384
    
    # Sözlükler
    query_dict = dict(zip(terms_df['term_id'], terms_df['query']))
    product_dict = dict(zip(items_df['item_id'], items_df['product_text']))
    
    # 1. Benzersiz Sorguları Bul ve Vektörize Et
    print("\nBenzersiz sorgular vektörize ediliyor...")
    unique_term_ids = sub_df['term_id'].unique()
    q_texts = ["query: " + str(query_dict.get(qid, "")) for qid in unique_term_ids]
    
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu"):
            q_embs = model.encode(q_texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
    query_emb_dict = dict(zip(unique_term_ids, q_embs))
    
    # 2. Benzersiz Ürünleri Bul ve Vektörize Et
    print("\nBenzersiz ürünler vektörize ediliyor (A100 GPU'da birkaç dakika sürebilir)...")
    unique_item_ids = sub_df['item_id'].unique()
    # items_df içinden sadece test setinde geçen ürünleri filtreleyelim (Hız için)
    test_items_df = items_df[items_df['item_id'].isin(set(unique_item_ids))]
    p_texts = ["passage: " + str(row.product_text) for row in test_items_df.itertuples()]
    
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu"):
            p_embs = model.encode(p_texts, batch_size=1024, show_progress_bar=True, normalize_embeddings=True)
    product_emb_dict = dict(zip(test_items_df['item_id'], p_embs))
    
    # Belleği boşalt
    del q_embs, p_embs
    torch.cuda.empty_cache()
    
    # 3. 3.3 Milyon Eşleşme İçin Benzerlik Skorlarının Hesaplanması (RAM Üzerinde Hızlı Dot Product)
    print("\nBenzerlik skorları hesaplanıyor...")
    scores = []
    
    # Chunk chunk işleyerek RAM taşmasını önleyelim
    chunk_size = 500000
    for i in tqdm(range(0, len(sub_df), chunk_size), desc="Puanlama"):
        chunk = sub_df.iloc[i:i+chunk_size]
        
        # Vektörleri matris formuna getir
        q_list = [query_emb_dict[row.term_id] for row in chunk.itertuples()]
        p_list = [product_emb_dict[row.item_id] for row in chunk.itertuples()]
        
        q_matrix = np.array(q_list, dtype='float32')
        p_matrix = np.array(p_list, dtype='float32')
        
        # Satır bazlı nokta çarpım (Dot product)
        chunk_scores = np.sum(q_matrix * p_matrix, axis=1)
        scores.extend(chunk_scores.tolist())
        
    sub_df['score'] = scores
    
    # Raw skorları kaydet (farklı threshold denemeleri için)
    print(f"Ham skorlar kaydediliyor: {paths['scores_out']}")
    sub_df[['id', 'score']].to_csv(paths['scores_out'], index=False)
    
    # 4. Varsayılan Eşik Değeriyle (0.85) Submission Oluşturma
    threshold = 0.85
    print(f"\nEşik değeri uygulanıyor (Threshold: {threshold})...")
    sub_df['prediction'] = (sub_df['score'] > threshold).astype(int)
    
    print(f"Kaggle Submission dosyası yazılıyor: {paths['sub_out']}")
    sub_df[['id', 'prediction']].to_csv(paths['sub_out'], index=False)
    print(f"Tahmin Dağılımı:\n{sub_df['prediction'].value_counts()}")
    print("\nİŞLEM BAŞARIYLA TAMAMLANDI!")

if __name__ == '__main__':
    main()
