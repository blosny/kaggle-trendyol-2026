"""
Kaggle Trendyol 2026 - Ultra Hızlı Cross-Encoder Tahmin Scripti
Amaç: 3.3M test çiftini paralel tokenization ve dinamik padding ile A100 GPU'da 
yaklaşık 5 dakika içinde puanlar ve ham skorları Drive'a kaydeder.
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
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
        'model_path': os.path.join(model_dir, 'cross-encoder-e5-ratio-1-3'),
        'scores_out': os.path.join(data_dir, 'cross_encoder_raw_scores.csv')
    }

class PairDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs
        
    def __len__(self):
        return len(self.pairs)
        
    def __getitem__(self, idx):
        return self.pairs[idx]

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
    
    # Sözlükler
    query_dict = dict(zip(terms_df['term_id'], terms_df['query']))
    product_dict = dict(zip(items_df['item_id'], items_df['product_text']))
    
    print("\nModel girdileri RAM üzerinde eşleştiriliyor...")
    pairs = []
    for row in tqdm(sub_df.itertuples(index=False), total=len(sub_df), desc="Veri Eşleme"):
        q = str(query_dict.get(row.term_id, ""))
        p = str(product_dict.get(row.item_id, ""))
        pairs.append((q, p))
        
    # Model & Tokenizer yükleme
    print("\nModel ve Tokenizer yükleniyor...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(paths['model_path'])
    model = AutoModelForSequenceClassification.from_pretrained(paths['model_path']).to(device)
    model.eval()
    
    # Dataset & DataLoader kurulumu (num_workers ile paralel tokenization)
    dataset = PairDataset(pairs)
    
    # collate_fn ile dinamik padding (sadece batch'teki en uzun metin kadar doldurur)
    def collate_fn(batch):
        queries = [x[0] for x in batch]
        passages = [x[1] for x in batch]
        tokenized = tokenizer(
            queries, 
            passages, 
            padding=True, 
            truncation=True, 
            max_length=192, 
            return_tensors="pt"
        )
        return tokenized
        
    batch_size = 512 # A100 GPU'da 512 batch size rahatlıkla sığacaktır
    dataloader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=4, 
        collate_fn=collate_fn
    )
    
    print(f"\nTahminler hesaplanıyor (Batch size: {batch_size}, Paralel Tokenization)...")
    scores = []
    
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu"):
            for batch in tqdm(dataloader, desc="Tahmin"):
                inputs = {k: v.to(device) for k, v in batch.items()}
                outputs = model(**inputs)
                # İkili sınıflandırma logits çıktılarını sigmoid ile olasılığa çevir
                logits = outputs.logits.squeeze(-1)
                probs = torch.sigmoid(logits)
                scores.extend(probs.cpu().numpy().tolist())
                
    # Skorları kaydet
    sub_df['score'] = scores
    print(f"\nHam skorlar Drive'a kaydediliyor: {paths['scores_out']}")
    sub_df[['id', 'score']].to_csv(paths['scores_out'], index=False)
    
    # 0.50 Varsayılan Eşik Değeriyle Hızlı Gönderi Yazalım
    sub_df['prediction'] = (sub_df['score'] > 0.50).astype(int)
    print(f"Varsayılan (0.50) Tahmin Dağılımı:\n{sub_df['prediction'].value_counts()}")
    print("\nİŞLEM BAŞARIYLA TAMAMLANDI!")

if __name__ == '__main__':
    main()
