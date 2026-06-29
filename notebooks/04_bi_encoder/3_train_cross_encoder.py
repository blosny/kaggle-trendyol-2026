"""
Colab Cross-Encoder Egitim (Training) Scripti
Calisma zamani: T4 GPU
"""
import warnings
warnings.filterwarnings("ignore")

import subprocess
subprocess.run(["pip", "install", "-q", "sentence-transformers", "pandas"], check=True)

from google.colab import drive
import os
drive.mount('/content/drive', force_remount=True)

import pandas as pd
from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers import InputExample
from torch.utils.data import DataLoader
import torch

DATA_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/data/train_with_balanced_negatives.csv'
MODEL_SAVE_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/models/cross-encoder-v3-balanced'
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

print("Egitim verisi yukleniyor...")
train_df = pd.read_csv(DATA_PATH)
print(f"Toplam Veri: {len(train_df)}")

# Cross-Encoder icin veriyi hazirlama
print("InputExample'lar olusturuluyor...")
train_samples = []
for _, row in train_df.iterrows():
    # Cross-Encoder dogrudan list[str, str] kabul eder. Prefix'lere (query:, passage:) gerek yoktur.
    train_samples.append(InputExample(texts=[str(row['query']), str(row['product_text'])], label=float(row['label'])))

# T4 GPU icin batch_size 32 gayet uygundur (max_length 128 oldugu surece RAM sorunu yaratmaz)
train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=32)

print("Model yukleniyor (dbmdz/bert-base-turkish-cased)...")
# num_labels=1: Cikti 0 ile 1 arasinda skora (sigmoid) donusur.
model = CrossEncoder('dbmdz/bert-base-turkish-cased', num_labels=1, max_length=128)

print("Egitim basliyor! (Tahmini sure: 10-15 dk)")
model.fit(
    train_dataloader=train_dataloader,
    epochs=1,
    warmup_steps=1000,
    output_path=MODEL_SAVE_DIR,
    show_progress_bar=True
)

print(f"\nModel basariyla egitildi! Google Drive'a yaziliyor...")
model.save(MODEL_SAVE_DIR) # Garanti olmasi icin tekrar manuel save

print("Google Drive senkronizasyonu saglaniyor (Lutfen bitmesini bekleyin)...")
drive.flush_and_unmount()
import time
time.sleep(5)
print("Islem tamamen bitti! Artik 'Disconnect and delete runtime' yapabilirsiniz.")
