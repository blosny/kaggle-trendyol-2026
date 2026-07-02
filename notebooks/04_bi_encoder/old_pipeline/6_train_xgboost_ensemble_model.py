"""
Colab Feature Engineering ve XGBoost Ensemble Scripti
Amaç: Sadece Derin Öğrenme (Cross-Encoder) skorlarına güvenmek yerine, 
geleneksel metin özelliklerini (Jaccard, kelime kesişimi) hesaplayıp hepsini XGBoost'a vermek.
"""
import warnings
warnings.filterwarnings("ignore")

import subprocess
subprocess.run(["pip", "install", "-q", "sentence-transformers", "pandas", "scikit-learn", "xgboost"], check=True)

from google.colab import drive
import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sentence_transformers.cross_encoder import CrossEncoder

drive.mount('/content/drive', force_remount=True)

VAL_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/data/val_split.csv'
MODEL_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/models/cross-encoder-v1'

print("Veri yükleniyor...")
# XGBoost'u hızlıca eğitmek için 60 bin satırlık validation setimizi kullanacağız.
df = pd.read_csv(VAL_PATH)

# --- 1. FEATURE ENGINEERING (Özellik Çıkarımı) ---
print("Özellikler (Features) hesaplanıyor...")

def jaccard_similarity(query, doc):
    q_set = set(str(query).lower().split())
    d_set = set(str(doc).lower().split())
    if not q_set or not d_set: return 0.0
    return len(q_set.intersection(d_set)) / len(q_set.union(d_set))

def word_overlap_ratio(query, doc):
    q_set = set(str(query).lower().split())
    d_set = set(str(doc).lower().split())
    if not q_set: return 0.0
    return len(q_set.intersection(d_set)) / len(q_set)

# Yeni kolonlar ekliyoruz
df['jaccard'] = df.apply(lambda x: jaccard_similarity(x['query'], x['product_text']), axis=1)
df['overlap_ratio'] = df.apply(lambda x: word_overlap_ratio(x['query'], x['product_text']), axis=1)
df['query_len'] = df['query'].astype(str).apply(len)
df['doc_len'] = df['product_text'].astype(str).apply(len)
df['len_diff'] = abs(df['query_len'] - df['doc_len'])

# --- 2. CROSS-ENCODER SKORLARI ---
print("Cross-Encoder ile Derin Öğrenme skorları hesaplanıyor (Bu işlem birkaç dakika sürebilir)...")
model = CrossEncoder(MODEL_PATH, max_length=128)
inputs = [[str(row['query']), str(row['product_text'])] for _, row in df.iterrows()]
df['ce_score'] = model.predict(inputs, batch_size=256, show_progress_bar=True)

# --- 3. XGBOOST EĞİTİMİ ---
print("\nXGBoost modeli eğitiliyor...")
features = ['jaccard', 'overlap_ratio', 'query_len', 'doc_len', 'len_diff', 'ce_score']
X = df[features]
y = df['label']

# Veriyi XGBoost için Train/Test (%80-%20) olarak bölüyoruz
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

xgb_model = xgb.XGBClassifier(
    n_estimators=100, 
    learning_rate=0.1, 
    max_depth=4, 
    random_state=42,
    eval_metric='logloss'
)

xgb_model.fit(X_train, y_train)

# --- 4. DEĞERLENDİRME ---
y_pred = xgb_model.predict(X_test)
xgb_f1 = f1_score(y_test, y_pred, average='macro')

print("\n" + "="*50)
print(f"🌲 XGBOOST ENSEMBLE MACRO F1 SKORU: {xgb_f1:.4f}")
print("="*50)

# Özelliklerin önem derecesi
importances = xgb_model.feature_importances_
print("\nModelin En Çok Önemsediği Özellikler:")
for feature, imp in zip(features, importances):
    print(f"- {feature}: {imp:.4f}")
