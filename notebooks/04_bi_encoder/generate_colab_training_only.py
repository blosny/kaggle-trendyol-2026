import nbformat as nbf
import os

def create_training_notebook():
    nb = nbf.v4.new_notebook()

    cell_1 = nbf.v4.new_markdown_cell("""# Trendyol 2026 Bi-Encoder Egitim Notebook
Bu notebook `train_with_negatives.csv` dosyasini alir ve `Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0` modelini egitir.

**ONEMLI:** Calisma zamani turunu **T4 GPU** olarak ayarlayin.""")

    cell_2 = nbf.v4.new_code_cell("""!pip install -q sentence-transformers datasets pandas tqdm""")

    cell_3 = nbf.v4.new_markdown_cell("""## 1. Drive Baglantisi ve Yol Ayarlari""")

    cell_4 = nbf.v4.new_code_cell("""from google.colab import drive
import os

drive.mount('/content/drive')

DATA_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/data/train_with_negatives.csv'
MODEL_SAVE_DIR = '/content/drive/MyDrive/kaggle-trendyol-2026/models/bi-encoder-v1'

os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
print(f"Data yolu   : {DATA_PATH}")
print(f"Model dizini: {MODEL_SAVE_DIR}")""")

    cell_5 = nbf.v4.new_markdown_cell("""## 2. Veri Yukleme""")

    cell_6 = nbf.v4.new_code_cell("""import pandas as pd

print("Egitim verisi yukleniyor...")
train_df = pd.read_csv(DATA_PATH)
print(f"Toplam Veri: {len(train_df)}")
print(train_df['label'].value_counts())""")

    cell_7 = nbf.v4.new_markdown_cell("""## 3. Model Egitimi (Bi-Encoder)

**Duzeltmeler:**
- `model_kwargs={"unpad_inputs": False}` → GTE modelinin bilinen CUDA bug'ini kapatir.
- `sentence_transformers.sentence_transformer.*` → Yeni import yollari kullanildi.
""")

    cell_8 = nbf.v4.new_code_cell("""import gc
import torch
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer.losses import MultipleNegativesRankingLoss
from sentence_transformers.sentence_transformer.training_args import BatchSamplers
from datasets import Dataset

# GPU ve bellek temizligi
gc.collect()
torch.cuda.empty_cache()

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Kullanilan cihaz: {device}")

# Sadece pozitif ornekleri al
pos = train_df[train_df['label'] == 1][['query', 'product_text']].dropna().reset_index(drop=True)
pos.columns = ['anchor', 'positive']
train_dataset = Dataset.from_pandas(pos)
print(f"Pozitif ornek sayisi: {len(pos)}")

# Model yukleme
# unpad_inputs=False → GTE modelinin CUDA device-side assert hatasini onler
print("Model yukleniyor...")
model = SentenceTransformer(
    'Trendyol/TY-ecomm-embed-multilingual-base-v1.2.0',
    trust_remote_code=True,
    model_kwargs={"unpad_inputs": False},
)
model.max_seq_length = 128

# PAD token duzeltmesi
if model.tokenizer.pad_token is None:
    model.tokenizer.pad_token = model.tokenizer.eos_token
    print("PAD token eos_token olarak ayarlandi.")

print(f"Model hazir. Max seq length: {model.max_seq_length}")

# Loss ve egitim parametreleri
train_loss = MultipleNegativesRankingLoss(model)

training_args = SentenceTransformerTrainingArguments(
    output_dir=MODEL_SAVE_DIR,
    num_train_epochs=1,
    per_device_train_batch_size=64,
    warmup_steps=500,
    fp16=True,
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

model.save_pretrained(MODEL_SAVE_DIR)
print(f"Model basariyla kaydedildi: {MODEL_SAVE_DIR}")""")

    nb['cells'] = [cell_1, cell_2, cell_3, cell_4, cell_5, cell_6, cell_7, cell_8]

    os.makedirs('notebooks/03_modeling', exist_ok=True)
    with open('notebooks/03_modeling/colab_training_only.ipynb', 'w', encoding='utf-8') as f:
        nbf.write(nb, f)

    print("Notebook basariyla olusturuldu.")

if __name__ == '__main__':
    create_training_notebook()
