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
import re
import pandas as pd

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

from src.features.negative_mining import NegativeMiner


def _fix_gender(row):
    if str(row.get("gender", "unknown")) == "unknown":
        title_lower = str(row.get("title", "")).lower()
        if re.search(r"\b(kadın|kadin|kız|bayan)\b", title_lower):
            return "kadın"
        if re.search(r"\b(erkek)\b", title_lower):
            return "erkek"
        if re.search(r"\b(unisex)\b", title_lower):
            return "unisex"
    return row.get("gender", "unknown")


def _fix_age_group(row):
    if str(row.get("age_group", "unknown")) == "unknown":
        title_lower = str(row.get("title", "")).lower()
        if re.search(r"\b(bebek|baby)\b", title_lower):
            return "bebek"
        if re.search(r"\b(çocuk|cocuk|kız|erkek çocuk)\b", title_lower):
            return "çocuk"
        if re.search(r"\b(yetişkin|yetiskin|kadın|kadin|erkek|bayan)\b", title_lower):
            return "yetişkin"
    return row.get("age_group", "unknown")


def _create_product_text(row):
    parts = []
    brand = str(row.get("brand", "Bilinmeyen Marka"))
    if brand != "Bilinmeyen Marka":
        parts.append(brand)
    parts.append(str(row.get("title", "")))
    category = str(row.get("category", "unknown")).replace("/", " > ")
    parts.append(f"[{category}]")

    demo = []
    gender = str(row.get("gender", "unknown"))
    age_group = str(row.get("age_group", "unknown"))
    if gender != "unknown":
        demo.append(gender)
    if age_group != "unknown":
        demo.append(age_group)
    if demo:
        parts.append(f"({' - '.join(demo)})")

    attrs = row.get("attributes")
    if pd.notna(attrs) and str(attrs) != "unknown":
        parts.append(str(attrs).replace(":,", ":"))

    return " ".join(parts)

for f in ("items.csv", "terms.csv", "training_pairs.csv"):
    p = os.path.join(DATA_DIR, f)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Drive'da eksik: {p}")

print(f"Negatif ayarı: hard={HARD_NEG_PER_QUERY}, easy={EASY_NEG_PER_QUERY}")
print("--- ADIM 1: Ön işleme ---")
items = pd.read_csv(os.path.join(DATA_DIR, "items.csv"))
terms = pd.read_csv(os.path.join(DATA_DIR, "terms.csv"))
train_pairs = pd.read_csv(os.path.join(DATA_DIR, "training_pairs.csv"))

if "product_text" not in items.columns:
    items["brand"] = items["brand"].fillna("Bilinmeyen Marka")
    if "gender" not in items.columns:
        items["gender"] = "unknown"
    if "age_group" not in items.columns:
        items["age_group"] = "unknown"
    if "category" not in items.columns:
        items["category"] = "unknown"
    if "attributes" not in items.columns:
        items["attributes"] = "unknown"
    items["gender"] = items.apply(_fix_gender, axis=1)
    items["age_group"] = items.apply(_fix_age_group, axis=1)
    items["product_text"] = items.apply(_create_product_text, axis=1)

print("--- ADIM 2: BM25 + negatif mining ---")
miner = NegativeMiner(train_pairs=train_pairs, terms=terms, items=items)
miner.build_bm25()

print("--- ADIM 3: Dataset oluştur ---")
df = miner.generate_negative_dataset(
    hard_neg_per_query=HARD_NEG_PER_QUERY,
    easy_neg_per_query=EASY_NEG_PER_QUERY,
)

out = os.path.join(DATA_DIR, "train_with_negatives.csv")
df.to_csv(out, index=False)

vc = df["label"].value_counts()
print(f"\nKaydedildi: {out}")
print(f"Toplam satır: {len(df):,}")
print(f"label=1: {vc.get(1, 0):,}")
print(f"label=0: {vc.get(0, 0):,}")
print(f"Pozitif oranı: {df['label'].mean():.1%}")
print("\n✅ Sonraki adım: colab_ce_train.py (v2 model)")
