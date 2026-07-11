"""
Trendyol Datathon 2026 - Rumeysa Trainer API Pipeline
Ayni anda iki farkli submission denemesi icin optimize edilmistir.
Ciktilar 'output_rumeysa' klasorune kaydedilir (cakismayi onler).
"""

# ============================================================
# 0. KURULUM VE YAPILANDIRMA
# ============================================================
SAMPLE_FRAC = 1.0       # TAM EGITIM
MODEL_NAME = "intfloat/multilingual-e5-large"  # Dev Model (560M Parametre)
MAX_LEN = 128
BATCH_SIZE = 64         # A100 (80GB) icin dev modelle guvenli batch size
EPOCHS = 2
LR = 2e-5

# Drive baglantisi
from google.colab import drive
drive.mount('/content/drive')

# GUNCEL DRIVE YOLUMUZ VE YENI CIKTI KLASORU
PROCESSED_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/data/processed'
RAW_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/data/etic/etic'

TRAIN_PATH = os.path.join(PROCESSED_DIR, 'train_v3_perfect_denoised.csv') # denoise yapmadiysaniz 'train_v3_perfect.csv' yapin
VAL_PATH = os.path.join(PROCESSED_DIR, 'val_test_1_15_v2.csv')
SUB_PATH = os.path.join(RAW_DIR, 'submission_text.csv')

OUTPUT_DIR = os.path.join(PROCESSED_DIR, 'output_trainer')
os.makedirs(OUTPUT_DIR, exist_ok=True)
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')

# Paket kontrolu
import subprocess
subprocess.run(['pip', 'install', '-q', 'transformers', 'accelerate', 'scikit-learn'], check=True)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# Türkçe karakter küçültme yardımcı fonksiyonu
def turkish_lower(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    return text.replace("I", "ı").replace("İ", "i").lower()

# ============================================================
# 1. VERI YUKLEME VE TRAIN/VAL AYIRIMI
# ============================================================
print("\n--- ADIM 1: Veri Yukleniyor ---")
if not os.path.exists(TRAIN_PATH):
    # Denoised yoksa normal perfect'e gec
    train_path_alt = os.path.join(PROCESSED_DIR, 'train_v3_perfect.csv')
    if os.path.exists(train_path_alt):
        print(f"[INFO] Denoised dosya bulunamadi, normal v3 perfect'e geciliyor: {train_path_alt}")
        TRAIN_PATH = train_path_alt
    else:
        raise FileNotFoundError(f"Train dosyasi bulunamadi: {TRAIN_PATH}")
        
if not os.path.exists(VAL_PATH):
    raise FileNotFoundError(f"Validation dosyasi bulunamadi: {VAL_PATH}")

train_df = pd.read_csv(TRAIN_PATH)
val_df = pd.read_csv(VAL_PATH)

if SAMPLE_FRAC < 1.0:
    print(f"Ornekleme yapiliyor... (%{int(SAMPLE_FRAC*100)})")
    
    # Train ornekle
    unique_train_terms = train_df['term_id'].unique()
    n_train_sample = int(len(unique_train_terms) * SAMPLE_FRAC)
    np.random.seed(SEED)
    sampled_train_terms = np.random.choice(unique_train_terms, size=n_train_sample, replace=False)
    train_df = train_df[train_df['term_id'].isin(sampled_train_terms)].reset_index(drop=True)
    
    # Val ornekle
    unique_val_terms = val_df['term_id'].unique()
    n_val_sample = int(len(unique_val_terms) * SAMPLE_FRAC)
    sampled_val_terms = np.random.choice(unique_val_terms, size=n_val_sample, replace=False)
    val_df = val_df[val_df['term_id'].isin(sampled_val_terms)].reset_index(drop=True)

print(f"Train: {len(train_df)} satir | Val: {len(val_df)} satir")

# ============================================================
# 2. DATASET VE TOKENIZER
# ============================================================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

class QueryProductDataset(Dataset):
    def __init__(self, df):
        self.queries = df['query'].astype(str).tolist()
        self.products = df['product_text'].astype(str).tolist()
        self.labels = df['label'].tolist() if 'label' in df.columns else None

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
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

train_ds = QueryProductDataset(train_df)
val_ds = QueryProductDataset(val_df)

# ============================================================
# 3. MODEL EGITIMI (TRAINER API)
# ============================================================
print("\n--- ADIM 2: Egitim Basliyor (Trainer) ---")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {'macro_f1': f1_score(labels, preds, average='macro')}

training_args = TrainingArguments(
    output_dir=CHECKPOINT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE * 2,
    learning_rate=LR,
    warmup_ratio=0.1,
    weight_decay=0.01,
    eval_strategy='steps',
    eval_steps=1000,
    save_strategy='steps',
    save_steps=1000,
    save_total_limit=2,
    logging_steps=100,
    fp16=True, # A100 icin hizlandirici
    load_best_model_at_end=True,
    metric_for_best_model='macro_f1',
    report_to='none',
    dataloader_num_workers=2,
    remove_unused_columns=False, # Trainer'in sutun silmesini engeller
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    compute_metrics=compute_metrics,
)

# CHECKPOINT KONTROLU
import glob
checkpoints = glob.glob(f"{CHECKPOINT_DIR}/checkpoint-*")
resume = True if len(checkpoints) > 0 else False

if resume:
    print("\n[INFO] Onceki egitim (checkpoint) bulundu, kalinan yerden devam ediliyor...")
else:
    print("\n[INFO] Sifirdan egitim basliyor...")

trainer.train(resume_from_checkpoint=resume)

# ============================================================
# 4. ESIK OPTIMIZASYONU
# ============================================================
print("\n--- ADIM 3: Esik Optimizasyonu ---")
pred_output = trainer.predict(val_ds)
probs = torch.softmax(torch.tensor(pred_output.predictions), dim=1)[:, 1].numpy()
val_labels = val_df['label'].values

best_thr, best_f1 = 0.5, 0
for thr in np.arange(0.05, 0.96, 0.05):
    preds = (probs >= thr).astype(int)
    f1 = f1_score(val_labels, preds, average='macro')
    if f1 > best_f1:
        best_f1 = f1; best_thr = thr
print(f'BEST threshold={best_thr:.2f} | val macro-F1={best_f1:.4f}')

trainer.save_model(f'{OUTPUT_DIR}/final_model')
tokenizer.save_pretrained(f'{OUTPUT_DIR}/final_model')
with open(f'{OUTPUT_DIR}/best_threshold.txt', 'w') as f:
    f.write(str(best_thr))

# ============================================================
# 5. TEST SETI TAHMINI (HIZLI PARCALI OKUMA)
# ============================================================
print("\n--- ADIM 4: Test Seti Tahmini ---")
import torch.nn.functional as F

chunk_size = 100000
all_ids, all_preds, all_probs_test = [], [], []

print("submission_text.csv okunuyor...", flush=True)
for chunk_df in pd.read_csv(SUB_PATH, chunksize=chunk_size):
    test_ds = QueryProductDataset(chunk_df)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=BATCH_SIZE*4, shuffle=False, num_workers=2)
    
    chunk_probs = []
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(trainer.model.device) for k, v in batch.items()}
            out = trainer.model(**batch)
            p = F.softmax(out.logits, dim=1)[:, 1].cpu().numpy()
            chunk_probs.extend(p)
            
    all_ids.extend(chunk_df['id'].tolist())
    all_probs_test.extend(chunk_probs)
    all_preds.extend((np.array(chunk_probs) >= best_thr).astype(int))
    
    print(f"  --> Islenen satir: {len(all_ids):,} / ~3,360,000", flush=True)

# Ciktilari kaydet
pd.DataFrame({'id': all_ids, 'prediction': all_preds}).to_csv(f'{OUTPUT_DIR}/submission_rumeysa.csv', index=False)
pd.DataFrame({'id': all_ids, 'transformer_proba': all_probs_test}).to_csv(f'{OUTPUT_DIR}/probs_rumeysa.csv', index=False)

print(f"\nTAMAMLANDI! (Rumeysa Scripti)")
print(f"Submission -> {OUTPUT_DIR}/submission_rumeysa.csv")
