"""
Trendyol Datathon 2026 - SADECE TAHMIN (INFERENCE)
Egitilmis modeli Drive'dan yukler ve submission.csv uretir.
"""

# ============================================================
# 0. KURULUM
# ============================================================
MODEL_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/data/etic/etic/output/best_model'
SUB_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/data/etic/etic/submission_text.csv'
OUTPUT_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/data/etic/etic/output'
MAX_LEN = 128
BATCH_SIZE = 128  # Egitim yapmadigimiz icin batch size'i buyultebiliriz
BEST_THR = 0.25   # Ekran goruntusundeki optimal esik degeriniz

# Drive baglantisi
from google.colab import drive
drive.mount('/content/drive')

import os
import subprocess
subprocess.run(['pip', 'install', '-q', 'transformers', 'accelerate', 'scikit-learn'], check=True)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Turkish lower casing helper
def turkish_lower(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    return text.replace("I", "ı").replace("İ", "i").lower()

# ============================================================
# 1. MODELI YUKLE
# ============================================================
print("\nEgitilmis model Drive'dan yukleniyor...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()
print("Model basariyla yuklendi!")

# ============================================================
# 2. TAHMIN ISLEMI
# ============================================================
class QueryProductDataset(Dataset):
    def __init__(self, queries, products):
        self.queries = queries
        self.products = products

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        # E5 modelinin bekledigi query: ve passage: formatini uyguluyoruz
        q_text = f"query: {turkish_lower(self.queries[idx])}"
        p_text = f"passage: {turkish_lower(self.products[idx])}"
        
        encoding = tokenizer(
            q_text,
            p_text,
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return {k: v.squeeze(0) for k, v in encoding.items()}

print("\nsubmission_text.csv isleniyor...")
chunk_size = 50000
all_ids = []
all_preds = []
all_raw_probs = []

# Daha hizli tahmin icin mixed precision
for chunk_df in pd.read_csv(SUB_PATH, chunksize=chunk_size):
    test_dataset = QueryProductDataset(
        chunk_df['query'].tolist(),
        chunk_df['product_text'].tolist()
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    chunk_probs = []
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.cuda.amp.autocast():
                outputs = model(**batch)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
            chunk_probs.extend(probs)

    chunk_probs = np.array(chunk_probs)
    chunk_preds = (chunk_probs >= BEST_THR).astype(int)

    all_ids.extend(chunk_df['id'].tolist())
    all_preds.extend(chunk_preds.tolist())
    all_raw_probs.extend(chunk_probs.tolist())

    processed = len(all_ids)
    print(f"  --> Islenen satir: {processed:,} / ~3,360,000", flush=True)

# ============================================================
# 3. KAYDET
# ============================================================
print("\nCiktilar Kaydediliyor...")
submission_df = pd.DataFrame({'id': all_ids, 'prediction': all_preds})
sub_out = os.path.join(OUTPUT_DIR, 'submission_e5_large_final.csv')
submission_df.to_csv(sub_out, index=False)

prob_df = pd.DataFrame({'id': all_ids, 'prob': all_raw_probs})
prob_out = os.path.join(OUTPUT_DIR, 'transformer_probs_e5_large_final.csv')
prob_df.to_csv(prob_out, index=False)

print(f"Kaggle icin hazir: {sub_out}")
print("TAMAMLANDI!")
