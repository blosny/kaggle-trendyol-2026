"""
Cross-Encoder / Bi-Encoder eşik optimizasyonu — val_test_1_15_v2.csv (term-disjoint, 1:15).

Kullanım:
  python scripts/optimize_threshold_v3.py --model-path models/cross-encoder-v3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parents[1]


def resolve_default_paths() -> tuple[Path, Path]:
    script_file = str(Path(__file__).resolve())
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root / "scripts"))
    try:
        from colab_paths import get_data_dir, get_model_dir

        data_dir = Path(get_data_dir(script_file))
        model_dir = Path(get_model_dir(script_file))
    except Exception:
        data_dir = repo_root / "data"
        model_dir = repo_root / "models"
    return (
        data_dir / "processed" / "val_test_1_15_v2.csv",
        data_dir / "processed" / "threshold_search_v3.json",
    )


DEFAULT_VAL, DEFAULT_OUT = resolve_default_paths()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--val-path", type=Path, default=DEFAULT_VAL)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--model-type", choices=["cross_encoder", "bi_encoder"], default="cross_encoder")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--sample", type=int, default=0, help="0=tüm val; >0 hızlı tarama için örnek")
    return p.parse_args()


def score_cross_encoder(model, df: pd.DataFrame, batch_size: int) -> np.ndarray:
    pairs = [[str(q), str(p)] for q, p in zip(df["query"], df["product_text"])]
    with torch.no_grad():
        return model.predict(pairs, batch_size=batch_size, show_progress_bar=True)


def score_bi_encoder(model, df: pd.DataFrame, batch_size: int, device: str) -> np.ndarray:
    q = ["query: " + str(x) for x in df["query"]]
    p = ["passage: " + str(x) for x in df["product_text"]]
    with torch.no_grad():
        qe = model.encode(q, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
        pe = model.encode(p, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
    return np.sum(qe * pe, axis=1)


def main() -> None:
    args = parse_args()
    if not args.val_path.exists():
        print(f"Hata: {args.val_path} yok")
        sys.exit(1)
    if not args.model_path.exists():
        print(f"Hata: model yok: {args.model_path}")
        sys.exit(1)

    val_df = pd.read_csv(args.val_path)
    val_df["label"] = val_df["label"].astype(int)
    if args.sample > 0 and len(val_df) > args.sample:
        val_df = val_df.sample(n=args.sample, random_state=42).reset_index(drop=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Val: {len(val_df):,} satır | model: {args.model_path} | device: {device}")

    if args.model_type == "cross_encoder":
        from sentence_transformers.cross_encoder import CrossEncoder

        model = CrossEncoder(str(args.model_path), max_length=128, device=device)
        scores = score_cross_encoder(model, val_df, args.batch_size)
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(str(args.model_path), device=device)
        scores = score_bi_encoder(model, val_df, args.batch_size, device)

    y_true = val_df["label"].values
    thresholds = np.arange(0.30, 0.901, 0.01)
    best_f1, best_t = 0.0, 0.5
    rows = []

    for t in thresholds:
        y_pred = (scores >= t).astype(int)
        f1m = f1_score(y_true, y_pred, average="macro")
        f10 = f1_score(y_true, y_pred, pos_label=0)
        f11 = f1_score(y_true, y_pred, pos_label=1)
        prec = precision_score(y_true, y_pred, average="macro", zero_division=0)
        rec = recall_score(y_true, y_pred, average="macro", zero_division=0)
        rows.append(
            {
                "threshold": float(t),
                "f1_macro": float(f1m),
                "f1_class0": float(f10),
                "f1_class1": float(f11),
                "precision_macro": float(prec),
                "recall_macro": float(rec),
            }
        )
        if f1m > best_f1:
            best_f1, best_t = f1m, float(t)

    result = {
        "best_threshold": best_t,
        "best_f1_macro": best_f1,
        "val_path": str(args.val_path),
        "model_path": str(args.model_path),
        "model_type": args.model_type,
        "n_val_rows": len(val_df),
        "pos_rate": float(val_df["label"].mean()),
        "scan": rows,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\nBest threshold: {best_t:.2f} | Macro F1: {best_f1:.4f}")
    print(f"Kaydedildi: {args.out}")


if __name__ == "__main__":
    main()
