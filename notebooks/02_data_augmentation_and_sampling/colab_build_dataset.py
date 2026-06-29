"""
Colab — train_with_negatives.csv üret (artırılmış negatif oranı).

Ön koşul (Drive'da):
  kaggle-trendyol-2026/data/items.csv
  kaggle-trendyol-2026/data/terms.csv
  kaggle-trendyol-2026/data/training_pairs.csv

Süre: ~30-60 dk (Colab CPU yeterli, GPU gerekmez).
Çıktı: data/train_with_negatives.csv (Drive'a yazılır)
"""
import warnings
warnings.filterwarnings("ignore")

import os
import subprocess
import sys

subprocess.run(["pip", "install", "-q", "rank-bm25", "pandas", "tqdm"], check=True)

from google.colab import drive
drive.mount("/content/drive", force_remount=True)

DATA_DIR = "/content/drive/MyDrive/kaggle-trendyol-2026/data"
REPO_DIR = "/content/kaggle-trendyol-2026"
REPO_URL = "https://github.com/blosny/kaggle-trendyol-2026.git"

# ── Negatif oranları (term başına) ───────────────────────────────────────────
HARD_NEG_PER_QUERY = 4   # BM25 hard negative
EASY_NEG_PER_QUERY = 2   # rastgele negative
# Tahmini: ~250K poz + ~108K neg → ~%70 pozitif

os.environ["KAGGLE_DATA_DIR"] = DATA_DIR

# Repo klonla (src modülleri için)
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, REPO_DIR], check=True)
sys.path.insert(0, REPO_DIR)

from src.data.preprocessing import DataPreprocessor
from src.features.negative_mining import NegativeMiner
from src.paths import data_path

for f in ("items.csv", "terms.csv", "training_pairs.csv"):
    p = os.path.join(DATA_DIR, f)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Drive'da eksik: {p}")

print(f"Negatif ayarı: hard={HARD_NEG_PER_QUERY}, easy={EASY_NEG_PER_QUERY}")
print("--- ADIM 1: Ön işleme ---")
pre = DataPreprocessor(data_dir=DATA_DIR)
pre.load_data()
pre.preprocess_items()

print("--- ADIM 2: BM25 + negatif mining ---")
miner = NegativeMiner(train_pairs=pre.train, terms=pre.terms, items=pre.items)
miner.build_bm25()

print("--- ADIM 3: Dataset oluştur ---")
df = miner.generate_negative_dataset(
    hard_neg_per_query=HARD_NEG_PER_QUERY,
    easy_neg_per_query=EASY_NEG_PER_QUERY,
)

out = data_path("train_with_negatives.csv")
df.to_csv(out, index=False)

vc = df["label"].value_counts()
print(f"\nKaydedildi: {out}")
print(f"Toplam satır: {len(df):,}")
print(f"label=1: {vc.get(1, 0):,}")
print(f"label=0: {vc.get(0, 0):,}")
print(f"Pozitif oranı: {df['label'].mean():.1%}")
print("\n✅ Sonraki adım: colab_ce_train.py (v2 model)")
