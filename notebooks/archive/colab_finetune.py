"""
Trendyol Datathon 2026 - BERTurk Fine-Tuning Pipeline
Rumeysa'nin train_v3_clean.csv ve submission_text.csv verileriyle
dbmdz/bert-base-turkish-cased modelini fine-tune eder.

KULLANIM:
1. Google Drive'da MyDrive/trendyol/ klasoru olustur
2. train_v3_clean.csv ve submission_text.csv dosyalarini oraya yukle
3. Bu kodu Colab'da calistir (T4 GPU veya daha iyisi)
"""

# ============================================================
# 0. KURULUM VE YAPILANDIRMA
# ============================================================
SAMPLE_FRAC = 1.0       # TAM EGITIM (%100 Veri)
MODEL_NAME = "intfloat/multilingual-e5-large"  # Dev Model (560M Parametre)
MAX_LEN = 128
BATCH_SIZE = 64         # A100 (80GB) icin dev modelle guvenli batch size
EPOCHS = 2              # 1 Milyon satir icin 2 epoch yeterli
LR = 2e-5
SEED = 42

# Drive baglantisi
from google.colab import drive
drive.mount('/content/drive')

import os
DATA_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/data/etic/etic'
OUTPUT_DIR = os.path.join(DATA_DIR, 'output')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Paket kontrolu
import subprocess
subprocess.run(['pip', 'install', '-q', 'transformers', 'accelerate', 'scikit-learn'], check=True)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ============================================================
# 1. VERI YUKLEME
# ============================================================
print("\n--- ADIM 1: Veri Yukleniyor ---")
train_path = os.path.join(DATA_DIR, 'train_v3_clean.csv')
sub_path = os.path.join(DATA_DIR, 'submission_text.csv')

if not os.path.exists(train_path):
    raise FileNotFoundError(f"Train dosyasi bulunamadi: {train_path}")
if not os.path.exists(sub_path):
    raise FileNotFoundError(f"Submission dosyasi bulunamadi: {sub_path}")

train_df = pd.read_csv(train_path)
print(f"Train seti: {len(train_df)} satir")
print(f"Label dagilimi:\n{train_df['label'].value_counts()}")
print(f"Type dagilimi:\n{train_df['type'].value_counts()}")

# Label'lari binary'ye cevir (eger soft label varsa)
if train_df['label'].nunique() > 2:
    print("\nSoft label tespit edildi, binary'ye cevriliyor...")
    train_df['label'] = (train_df['label'] >= 0.5).astype(int)

# Ornekleme (hizli test icin)
if SAMPLE_FRAC < 1.0:
    print(f"\nSAMPLE_FRAC={SAMPLE_FRAC} -> Ornekleme yapiliyor...")
    unique_terms = train_df['term_id'].unique()
    n_sample = int(len(unique_terms) * SAMPLE_FRAC)
    np.random.seed(SEED)
    sampled_terms = np.random.choice(unique_terms, size=n_sample, replace=False)
    train_df = train_df[train_df['term_id'].isin(sampled_terms)].reset_index(drop=True)
    print(f"Ornekleme sonrasi: {len(train_df)} satir, {len(sampled_terms)} sorgu")

# ============================================================
# 2. TERM_ID BAZLI TRAIN/VAL AYIRIMI (SIZINTISIZ)
# ============================================================
print("\n--- ADIM 2: Train/Val Ayirimi (term_id bazli, sizintisiz) ---")
gkf = GroupKFold(n_splits=5)
train_idx, val_idx = next(gkf.split(train_df, groups=train_df['term_id']))

train_data = train_df.iloc[train_idx].reset_index(drop=True)
val_data = train_df.iloc[val_idx].reset_index(drop=True)

print(f"Train: {len(train_data)} satir ({train_data['label'].mean():.3f} pozitif oran)")
print(f"Val:   {len(val_data)} satir ({val_data['label'].mean():.3f} pozitif oran)")

# ============================================================
# 3. DATASET VE DATALOADER
# ============================================================
print("\n--- ADIM 3: Tokenizer ve DataLoader Hazirlaniyor ---")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class QueryProductDataset(Dataset):
    def __init__(self, queries, products, labels=None):
        self.queries = queries
        self.products = products
        self.labels = labels

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        encoding = tokenizer(
            str(self.queries[idx]),
            str(self.products[idx]),
            max_length=MAX_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_dataset = QueryProductDataset(
    train_data['query'].tolist(),
    train_data['product_text'].tolist(),
    train_data['label'].tolist()
)
val_dataset = QueryProductDataset(
    val_data['query'].tolist(),
    val_data['product_text'].tolist(),
    val_data['label'].tolist()
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2)

print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

# ============================================================
# 4. MODEL EGITIMI
# ============================================================
print("\n--- ADIM 4: Model Egitimi Basliyor ---")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
model.to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=LR, total_steps=total_steps)

best_f1 = 0
best_threshold = 0.5

scaler = torch.cuda.amp.GradScaler()

for epoch in range(EPOCHS):
    # --- Train ---
    model.train()
    total_loss = 0
    for i, batch in enumerate(train_loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        
        with torch.cuda.amp.autocast():
            outputs = model(**batch)
            loss = outputs.loss
            
        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()
        
        total_loss += loss.item()
        
        if (i + 1) % 500 == 0:
            print(f"  Epoch {epoch+1} - Adim: {i+1:,} / {len(train_loader):,} | Kayip (Loss): {loss.item():.4f}", flush=True)

    avg_loss = total_loss / len(train_loader)

    # --- Validation ---
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in val_loader:
            labels = batch.pop('labels')
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # Esik optimizasyonu
    best_epoch_f1 = 0
    best_epoch_thr = 0.5
    for thr in np.arange(0.1, 0.95, 0.05):
        preds = (all_probs >= thr).astype(int)
        f1 = f1_score(all_labels, preds, average='macro')
        if f1 > best_epoch_f1:
            best_epoch_f1 = f1
            best_epoch_thr = thr

    if best_epoch_f1 > best_f1:
        best_f1 = best_epoch_f1
        best_threshold = best_epoch_thr
        # En iyi modeli kaydet
        model.save_pretrained(os.path.join(OUTPUT_DIR, 'best_model'))
        tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, 'best_model'))

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | "
          f"Val F1-Macro: {best_epoch_f1:.4f} | Best Thr: {best_epoch_thr:.2f}")

print(f"\nEn iyi F1-Macro: {best_f1:.4f} (Threshold: {best_threshold:.2f})")

# ============================================================
# 5. TEST SETI TAHMINI (SUBMISSION)
# ============================================================
print("\n--- ADIM 5: Test Seti Tahmini ---")

# En iyi modeli yukle
model = AutoModelForSequenceClassification.from_pretrained(
    os.path.join(OUTPUT_DIR, 'best_model')
)
model.to(device)
model.eval()

# submission_text.csv'yi parcalar halinde oku ve tahmin yap
print("submission_text.csv yukleniyor ve tahminler hesaplaniyor...")
chunk_size = 50000
all_ids = []
all_preds = []
all_raw_probs = []

for chunk_df in pd.read_csv(sub_path, chunksize=chunk_size):
    test_dataset = QueryProductDataset(
        chunk_df['query'].tolist(),
        chunk_df['product_text'].tolist()
    )
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=2)

    chunk_probs = []
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
            chunk_probs.extend(probs)

    chunk_probs = np.array(chunk_probs)
    chunk_preds = (chunk_probs >= best_threshold).astype(int)

    all_ids.extend(chunk_df['id'].tolist())
    all_preds.extend(chunk_preds.tolist())
    all_raw_probs.extend(chunk_probs.tolist())

    processed = len(all_ids)
    print(f"  --> Islenen satir: {processed:,} / ~3,360,000", flush=True)

print(f"\nToplam tahmin: {len(all_preds):,}")

# ============================================================
# 6. CIKTILARI KAYDET
# ============================================================
print("\n--- ADIM 6: Ciktilar Kaydediliyor ---")

# Submission CSV
submission_df = pd.DataFrame({'id': all_ids, 'prediction': all_preds})
sub_out = os.path.join(OUTPUT_DIR, 'submission_transformer.csv')
submission_df.to_csv(sub_out, index=False)
print(f"Submission: {sub_out}")
print(f"  Pozitif: {sum(all_preds):,} / {len(all_preds):,} "
      f"(%{100*sum(all_preds)/len(all_preds):.2f})")

# Ham olasiliklar (ensemble icin)
prob_df = pd.DataFrame({'id': all_ids, 'prob': all_raw_probs})
prob_out = os.path.join(OUTPUT_DIR, 'transformer_probabilities.csv')
prob_df.to_csv(prob_out, index=False)
print(f"Olasiliklar: {prob_out}")

# Esik bilgisi
info_out = os.path.join(OUTPUT_DIR, 'run_info.txt')
with open(info_out, 'w') as f:
    f.write(f"Model: {MODEL_NAME}\n")
    f.write(f"Sample Frac: {SAMPLE_FRAC}\n")
    f.write(f"Best Val F1-Macro: {best_f1:.4f}\n")
    f.write(f"Best Threshold: {best_threshold:.2f}\n")
    f.write(f"Epochs: {EPOCHS}\n")
    f.write(f"Batch Size: {BATCH_SIZE}\n")
    f.write(f"Max Length: {MAX_LEN}\n")
    f.write(f"Pozitif Tahmin Orani: %{100*sum(all_preds)/len(all_preds):.2f}\n")
print(f"Bilgi: {info_out}")

print("\n" + "="*55)
print("TAMAMLANDI!")
print(f"En iyi Val F1-Macro: {best_f1:.4f}")
print(f"Optimal Threshold: {best_threshold:.2f}")
print(f"Ciktilar: {OUTPUT_DIR}")
print("="*55)
