"""
Trendyol Datathon 2026 - Cross-Encoder Denoising Script
Loads the best trained model, scores negative samples in train_v3_perfect.csv,
and drops false negatives (where model prediction is highly confident > 0.90).
"""

# ============================================================
# 0. CONFIGURATION
# ============================================================
MODEL_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/data/etic/etic/output/best_model'
TRAIN_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/data/processed/train_v3_perfect.csv'
OUTPUT_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/data/processed/train_v3_perfect_denoised.csv'

MAX_LEN = 128
BATCH_SIZE = 128
DENOISE_THRESHOLD = 0.90

# Drive mount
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
from tqdm import tqdm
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
# 1. LOAD MODEL
# ============================================================
print("\nLoading model from Drive...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
model.to(device)
model.eval()
print("Model loaded successfully!")

# ============================================================
# 2. DATASET DEFINITION
# ============================================================
class QueryProductDataset(Dataset):
    def __init__(self, queries, products):
        self.queries = queries
        self.products = products

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        # Apply E5 prefix template for queries and products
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

# ============================================================
# 3. DENOISING LOOP
# ============================================================
print(f"\nLoading dataset from {TRAIN_PATH}...")
df = pd.read_csv(TRAIN_PATH)

pos_df = df[df['label'] == 1].reset_index(drop=True)
neg_df = df[df['label'] == 0].reset_index(drop=True)

print(f"Positives: {len(pos_df):,} | Negatives: {len(neg_df):,}")

# Score negatives in batches
test_dataset = QueryProductDataset(
    neg_df['query'].tolist(),
    neg_df['product_text'].tolist()
)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

neg_probs = []
print("Scoring negative samples with Cross-Encoder...")
with torch.no_grad():
    for batch in tqdm(test_loader, desc="Scoring"):
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.cuda.amp.autocast():
            outputs = model(**batch)
        probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
        neg_probs.extend(probs)

neg_probs = np.array(neg_probs)
neg_df['fn_score'] = neg_probs

# Identify false negatives
false_negatives = neg_df[neg_df['fn_score'] > DENOISE_THRESHOLD]
print(f"\n[Denoise Report]")
print(f"Total negatives processed: {len(neg_df):,}")
print(f"False negatives dropped (score > {DENOISE_THRESHOLD}): {len(false_negatives):,} ({100*len(false_negatives)/len(neg_df):.2f}%)")

clean_neg_df = neg_df[neg_df['fn_score'] <= DENOISE_THRESHOLD].drop(columns=['fn_score'])

# Combine clean negatives with positives
final_df = pd.concat([pos_df, clean_neg_df], ignore_index=True)
final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"\nFinal dataset size after denoising: {len(final_df):,}")
final_df.to_csv(OUTPUT_PATH, index=False)
print(f"Denoised dataset saved to: {OUTPUT_PATH}")
print("FINISHED!")
