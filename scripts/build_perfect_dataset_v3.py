"""
Trendyol 2026 — Profesyonel veri seti mükemmelleştirme pipeline (v3, hızlı).

Çıktılar (data/processed/):
  - train_v3_perfect.csv
  - val_test_1_15_v2.csv
  - term_split_v3.json
  - dataset_audit_v3.json
"""

from __future__ import annotations

import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROCESSED = DATA_DIR / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_NEG_RATIO = 3
VAL_NEG_RATIO = 15
VAL_TERM_RATIO = 0.15
HARD_NEG_TYPES = {
    "k3_tfidf_hard",
    "k4_passage_tfidf",
    "k5_dense_hard",
    "brand_buster_hard",
    "k2_structural",
}

random.seed(SEED)
np.random.seed(SEED)


def get_paths() -> dict[str, Path]:
    return {
        "source": PROCESSED / "train_v2_clean.csv",
        "items": DATA_DIR / "items.csv",
        "train_out": PROCESSED / "train_v3_perfect.csv",
        "val_out": PROCESSED / "val_test_1_15_v2.csv",
        "split_out": PROCESSED / "term_split_v3.json",
        "audit_out": PROCESSED / "dataset_audit_v3.json",
    }


def turkish_lower(text: str) -> str:
    if not isinstance(text, str):
        text = str(text)
    return text.replace("I", "ı").replace("İ", "i").lower()


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip())


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9çğıöşü]+", turkish_lower(text)))


def clean_product_text(text: str) -> str:
    t = normalize_ws(text)
    t = re.sub(r"\bunknown\b", "", t, flags=re.IGNORECASE)
    t = re.sub(r"Belirtilmemiş Cinsiyet", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\(\s*-\s*\)", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def token_overlap_ratio(query: str, product: str) -> float:
    q = [t for t in re.findall(r"[a-z0-9çğıöşü]+", turkish_lower(query)) if len(t) >= 3]
    if not q:
        return 0.0
    p = tokenize(product)
    return sum(1 for t in q if t in p) / len(q)


def vectorized_fn_mask(neg_df: pd.DataFrame) -> pd.Series:
    """Vektörize false-negative filtresi."""
    queries = neg_df["query"].astype(str).apply(turkish_lower).str.strip()
    products = neg_df["product_text"].astype(str).apply(turkish_lower)

    contain = pd.Series(
        [len(q) >= 4 and q in p for q, p in zip(queries, products)],
        index=neg_df.index,
    )
    overlap = pd.Series(
        [token_overlap_ratio(q, p) for q, p in zip(neg_df["query"], neg_df["product_text"])],
        index=neg_df.index,
    )
    hard = neg_df["type"].isin(HARD_NEG_TYPES)
    return contain | (overlap >= 0.85) | (hard & (overlap >= 0.55))


def split_terms(unique_terms: np.ndarray) -> tuple[set[str], set[str]]:
    tr, va = train_test_split(unique_terms, test_size=VAL_TERM_RATIO, random_state=SEED)
    return set(tr), set(va)


def rebalance_group(
    qid: str,
    q_text: str,
    pos_df: pd.DataFrame,
    neg_df: pd.DataFrame,
    item_text: dict[str, str],
    all_item_ids: list[str],
    ratio: int,
) -> list[dict]:
    pos_rows = pos_df.drop_duplicates("item_id")
    pos_iids = set(pos_rows["item_id"])
    needed = len(pos_rows) * ratio

    neg_df = neg_df.drop_duplicates("item_id")
    neg_df = neg_df[~neg_df["item_id"].isin(pos_iids)]
    hard = neg_df[neg_df["type"].isin(HARD_NEG_TYPES)]
    easy = neg_df[~neg_df["type"].isin(HARD_NEG_TYPES)]

    # Literatür: easy + hard karışımı. Mümkünse negatiflerin ~%35'i hard olsun.
    hard_target = min(len(hard), max(1, int(round(needed * 0.35))))
    easy_target = needed - hard_target

    selected_parts = []
    if len(hard) > 0:
        selected_parts.append(hard.head(hard_target))
    if len(easy) > 0:
        selected_parts.append(easy.head(easy_target))
    selected = pd.concat(selected_parts, ignore_index=True) if selected_parts else neg_df.head(0)
    used = pos_iids | set(selected["item_id"])

    rows: list[dict] = []
    for _, r in pos_rows.iterrows():
        rows.append(
            {
                "term_id": qid,
                "item_id": r["item_id"],
                "query": q_text,
                "product_text": r["product_text"],
                "label": 1,
                "type": "positive",
            }
        )

    for _, r in selected.iterrows():
        rows.append(
            {
                "term_id": qid,
                "item_id": r["item_id"],
                "query": q_text,
                "product_text": r["product_text"],
                "label": 0,
                "type": r["type"],
            }
        )

    attempts = 0
    while len([x for x in rows if x["label"] == 0]) < needed and attempts < needed * 50:
        attempts += 1
        cand = random.choice(all_item_ids)
        if cand in used:
            continue
        used.add(cand)
        rows.append(
            {
                "term_id": qid,
                "item_id": cand,
                "query": q_text,
                "product_text": item_text.get(cand, ""),
                "label": 0,
                "type": "random_easy_pad",
            }
        )
    return rows


def build_item_pool(source_df: pd.DataFrame) -> tuple[dict[str, str], list[str]]:
    item_text = dict(zip(source_df["item_id"], source_df["product_text"]))
    return item_text, list(dict.fromkeys(item_text.keys()))


def process_split(
    df: pd.DataFrame,
    terms: set[str],
    item_text: dict[str, str],
    all_item_ids: list[str],
    ratio: int,
    desc: str,
) -> pd.DataFrame:
    part = df[df["term_id"].isin(terms)].copy()
    part["product_text"] = part["product_text"].map(clean_product_text)
    part = part[part["product_text"].str.len() > 0]

    pos_keys = part.loc[part["label"] == 1, ["term_id", "item_id"]].drop_duplicates()
    pos_keys["_pos"] = 1
    part = part.merge(pos_keys, on=["term_id", "item_id"], how="left")
    part = part[~((part["label"] == 0) & (part["_pos"] == 1))]
    part = part.drop(columns=["_pos"])

    neg = part[part["label"] == 0]
    fn_mask = vectorized_fn_mask(neg)
    drop_idx = set(neg.index[fn_mask])
    part = part.drop(index=drop_idx)

    final: list[dict] = []
    for qid, grp in tqdm(part.groupby("term_id"), desc=desc):
        pos = grp[grp["label"] == 1]
        neg_g = grp[grp["label"] == 0]
        if len(pos) == 0:
            continue
        q_text = str(pos.iloc[0]["query"])
        final.extend(rebalance_group(qid, q_text, pos, neg_g, item_text, all_item_ids, ratio))

    out = pd.DataFrame(final)
    out["label"] = out["label"].astype(int)
    out = out.drop_duplicates(["term_id", "item_id"])
    return out.sample(frac=1, random_state=SEED).reset_index(drop=True)


def audit(train_df: pd.DataFrame, val_df: pd.DataFrame) -> dict:
    train_terms = set(train_df["term_id"])
    val_terms = set(val_df["term_id"])

    def pack(df: pd.DataFrame, name: str) -> dict:
        pos = int((df["label"] == 1).sum())
        neg = int((df["label"] == 0).sum())
        neg_df = df[df["label"] == 0]
        fn = int(vectorized_fn_mask(neg_df).sum()) if len(neg_df) else 0
        return {
            "name": name,
            "rows": len(df),
            "positives": pos,
            "negatives": neg,
            "neg_per_pos": round(neg / max(pos, 1), 4),
            "pos_pct": round(100 * pos / max(len(df), 1), 4),
            "unique_terms": int(df["term_id"].nunique()),
            "duplicates": int(df.duplicated(["term_id", "item_id"]).sum()),
            "residual_fn_suspect": fn,
            "type_counts": df["type"].value_counts().to_dict(),
        }

    train_pairs = set(zip(train_df["term_id"], train_df["item_id"]))
    val_pairs = set(zip(val_df["term_id"], val_df["item_id"]))
    train_pos = set(zip(train_df[train_df["label"] == 1]["term_id"], train_df[train_df["label"] == 1]["item_id"]))
    val_pos = set(zip(val_df[val_df["label"] == 1]["term_id"], val_df[val_df["label"] == 1]["item_id"]))

    return {
        "leakage": {
            "term_overlap": len(train_terms & val_terms),
            "pair_overlap": len(train_pairs & val_pairs),
            "positive_pair_overlap": len(train_pos & val_pos),
        },
        "train": pack(train_df, "train_v3_perfect"),
        "val": pack(val_df, "val_test_1_15_v2"),
    }


def main() -> None:
    paths = get_paths()
    if not paths["source"].exists():
        print(f"Hata: {paths['source']} yok")
        sys.exit(1)

    print(f"Yükleniyor: {paths['source']}")
    df = pd.read_csv(paths["source"])
    df["label"] = df["label"].astype(int)

    train_terms, val_terms = split_terms(np.array(df["term_id"].unique()))
    print(f"Terms train={len(train_terms)} val={len(val_terms)}")

    item_text, all_item_ids = build_item_pool(df)

    train_v3 = process_split(
        df, train_terms, item_text, all_item_ids, TRAIN_NEG_RATIO, "Train v3"
    )
    val_v2 = process_split(
        df, val_terms, item_text, all_item_ids, VAL_NEG_RATIO, "Val 1:15"
    )

    report = audit(train_v3, val_v2)
    print(json.dumps(report, indent=2, ensure_ascii=False))

    train_v3.to_csv(paths["train_out"], index=False)
    val_v2.to_csv(paths["val_out"], index=False)
    with open(paths["split_out"], "w", encoding="utf-8") as f:
        json.dump(
            {"seed": SEED, "train_terms": sorted(train_terms), "val_terms": sorted(val_terms)},
            f,
            ensure_ascii=False,
        )
    with open(paths["audit_out"], "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nOK:\n  {paths['train_out']}\n  {paths['val_out']}")
    if report["leakage"]["term_overlap"] != 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
