"""
Bu dosyanin tamamini kopyalayip Colab'da tek bir hucreye yapistirin.
Calisma zamani: T4 GPU
Model: intfloat/multilingual-e5-large
"""

import warnings
warnings.filterwarnings("ignore")

import subprocess
subprocess.run(["pip", "install", "-q", "sentence-transformers", "datasets", "pandas"], check=True)

# ── 1. DRIVE + YOL ───────────────────────────────────────────────────────────
from google.colab import drive
import os

drive.mount('/content/drive', force_remount=True)

DATA_PATH      = '/content/drive/MyDrive/kaggle-trendyol-2026/data/train_with_negatives.csv'
MODEL_SAVE_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/models/e5-base-v1'
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ── 2. IMPORT ────────────────────────────────────────────────────────────────
import gc, pandas as pd, torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.losses import MultipleNegativesRankingLoss
from sentence_transformers.training_args import BatchSamplers

# ── 3. VERI ──────────────────────────────────────────────────────────────────
print("Veri yukleniyor...")
train_df = pd.read_csv(DATA_PATH)
pos = train_df[train_df['label'] == 1][['query', 'product_text']].dropna().reset_index(drop=True)

# E5 modeli icin zorunlu prefix: query ve passage
# Bu sayede model arama ve dokuman rollerini ayirt edebiliyor
pos['anchor']   = "query: "    + pos['query']
pos['positive'] = "passage: "  + pos['product_text']
pos = pos[['anchor', 'positive']]

train_dataset = Dataset.from_pandas(pos)
print(f"Pozitif ornek: {len(pos)}")
print(f"Ornek anchor  : {pos['anchor'].iloc[0][:80]}...")
print(f"Ornek positive: {pos['positive'].iloc[0][:80]}...")

device = "cuda" if torch.cuda.is_available() else "cpu"
gc.collect()
print(f"Cihaz: {device}")

# ── 4. MODEL ─────────────────────────────────────────────────────────────────
# multilingual-e5-base: T4 GPU'ya rahat sigar, custom code yok,
# multilingual retrieval benchmark'larda cok guclu
MODEL_NAME = 'intfloat/multilingual-e5-base'
print(f"Model yukleniyor: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)
model.max_seq_length = 128
print(f"Model hazir | max_seq_length={model.max_seq_length}")

# ── 5. EGITIM ────────────────────────────────────────────────────────────────
train_loss = MultipleNegativesRankingLoss(model)

training_args = SentenceTransformerTrainingArguments(
    output_dir=MODEL_SAVE_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=32,
    gradient_accumulation_steps=2,    # efektif batch = 32 * 2 = 64
    warmup_steps=500,
    fp16=(device == "cuda"),
    logging_steps=100,
    save_strategy="epoch",
    batch_sampler=BatchSamplers.NO_DUPLICATES,
    report_to="none",
)

trainer = SentenceTransformerTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    loss=train_loss,
)

print("Egitim basliyor!")
trainer.train()

# ── 6. KAYDET ────────────────────────────────────────────────────────────────
model.save_pretrained(MODEL_SAVE_DIR)
print(f"\nModel kaydedildi: {MODEL_SAVE_DIR}")
