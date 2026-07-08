"""
Kaggle Trendyol 2026 - Cross-Encoder Değerlendirme ve Eşik Optimizasyonu
Amaç: val_test_1_15_v2.csv üzerinde macro-F1 için optimal threshold bulur.
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
from sentence_transformers.cross_encoder import CrossEncoder
from sklearn.metrics import f1_score, precision_score, recall_score


def get_paths():
    try:
        from google.colab import drive
        drive.mount("/content/drive", force_remount=True)
        data_dir = "/content/drive/MyDrive/kaggle-trendyol-2026/data"
        model_dir = "/content/drive/MyDrive/kaggle-trendyol-2026/models"
    except ImportError:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../data"))
        model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../models"))

    return {
        "val_split": os.path.join(data_dir, "processed", "val_test_1_15_v2.csv"),
        "model_path": os.path.join(model_dir, "cross-encoder-v3"),
    }


def main():
    paths = get_paths()

    print(f"Validation seti yükleniyor: {paths['val_split']}")
    if not os.path.exists(paths["val_split"]):
        print(f"Hata: {paths['val_split']} bulunamadı!")
        sys.exit(1)

    val_df = pd.read_csv(paths["val_split"])
    val_df["label"] = val_df["label"].astype(int)
    print(f"Validation çift sayısı: {len(val_df)}")
    print(
        f"Dağılım: pozitif={int((val_df['label'] == 1).sum()):,} "
        f"negatif={int((val_df['label'] == 0).sum()):,}"
    )

    if not os.path.exists(paths["model_path"]):
        print(f"Hata: Model bulunamadı: {paths['model_path']}")
        sys.exit(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CrossEncoder(paths["model_path"], max_length=192, device=device)

    inputs = [[str(row["query"]), str(row["product_text"])] for _, row in val_df.iterrows()]
    with torch.no_grad():
        scores = model.predict(inputs, batch_size=256, show_progress_bar=True)

    y_true = val_df["label"].values
    best_f1 = 0.0
    best_thresh = 0.5
    thresholds = np.arange(0.30, 0.901, 0.01)
    results = []

    for t in thresholds:
        y_pred = (scores >= t).astype(int)
        f1 = f1_score(y_true, y_pred, average="macro")
        prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
        results.append({"Threshold": t, "F1 (Macro)": f1, "Precision": prec, "Recall": rec})
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t

    print(pd.DataFrame(results).round(4).to_string(index=False))
    print("\n" + "=" * 50)
    print(f"EN İYİ THRESHOLD: {best_thresh:.2f}")
    print(f"EN İYİ MACRO F1   : {best_f1:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
