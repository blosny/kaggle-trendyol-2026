"""
Colab Threshold (Eşik) Optimizasyon Scripti
Amaç: Eğittiğimiz Cross-Encoder modelinin validation set üzerindeki tahminlerini alarak
F1 skorunu maksimize eden en iyi eşik değerini bulmak. Kaggle'a körü körüne 0.5 ile
göndermek yerine bu eşik değeri ile göndereceğiz.
"""
import warnings
warnings.filterwarnings("ignore")

import subprocess
subprocess.run(["pip", "install", "-q", "sentence-transformers", "pandas", "scikit-learn"], check=True)

from google.colab import drive
import os
import pandas as pd
import numpy as np
from sentence_transformers.cross_encoder import CrossEncoder
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm.auto import tqdm

drive.mount('/content/drive', force_remount=True)

VAL_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/data/val_split.csv'
MODEL_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/models/cross-encoder-v3-balanced'

print(f"Validation verisi yükleniyor: {VAL_PATH}")
val_df = pd.read_csv(VAL_PATH)
print(f"Toplam Veri Sayısı: {len(val_df)}")

print("Cross-Encoder Modeli yükleniyor...")
model = CrossEncoder(MODEL_PATH, max_length=128)

print("Validation seti puanlanıyor (Bu işlem birkaç dakika sürebilir)...")
# Cross-Encoder predict metodu otomatik batch işler
inputs = [[str(row['query']), str(row['product_text'])] for _, row in val_df.iterrows()]
scores = model.predict(inputs, batch_size=256, show_progress_bar=True)

# Gerçek etiketler
y_true = val_df['label'].values

print("\nFarklı Threshold (Eşik) Değerleri için F1 Skorları Hesaplanıyor...")
best_f1 = 0
best_thresh = 0.5
results = []

thresholds = np.arange(0.1, 0.95, 0.05)
for t in thresholds:
    y_pred = (scores > t).astype(int)
    f1 = f1_score(y_true, y_pred, average='macro')
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    
    results.append({'Threshold': t, 'F1 (Macro)': f1, 'Precision': precision, 'Recall': recall})
    
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = t

results_df = pd.DataFrame(results)
print("\n--- Tüm Threshold Sonuçları ---")
print(results_df.round(4).to_string(index=False))

print("\n" + "="*50)
print(f"🏆 EN İYİ THRESHOLD: {best_thresh:.2f}")
print(f"🏆 EN İYİ MACRO F1 SKORU: {best_f1:.4f}")
print("="*50)

print("\nBundan sonraki tahminlerde eşik değerini 0.5 yerine bu yeni değeri kullanacağız!")
