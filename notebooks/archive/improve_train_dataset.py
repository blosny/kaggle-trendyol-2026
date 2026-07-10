"""
Train Veri Seti Iyilestirici (Lokal) - Rumeysa Analiz Bulgularina Dayali
Yapilan islemler:
  1. k3_tfidf_hard / k4_passage_tfidf / k5_dense_hard katmanlarindaki
     yanlis negatifleri (false negatives) tespit edip cikarir.
     Kural: query terimi urunun yaprak kategorisinde geciyorsa -> sil.
  2. Tum label'lari binary'ye cevirir (1.0 -> 1, digerleri -> 0).
  3. Silinen satirlarin yerine temiz rastgele negatiflerle doldurarak
     tam 1:3 oranini korur.
  4. product_text icindeki "unknown" placeholder'larini temizler.
"""

import os
import re
import pandas as pd
import random
from tqdm import tqdm
from collections import defaultdict

def main():
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data'))
    processed_dir = os.path.join(data_dir, 'processed')
    os.makedirs(processed_dir, exist_ok=True)

    # --- 1. Verileri Yukle ---
    print("Veriler yukleniyor (buyuk dosyalar, 1-2 dk surebilir)...")
    train_df = pd.read_csv(os.path.join(data_dir, 'colab-data', 'train_final_ratio_1_3_advanced_clean.csv'))
    items_df = pd.read_csv(os.path.join(data_dir, 'items_preprocessed.csv'),
                           usecols=['item_id', 'category', 'title', 'product_text'])

    print(f"Train seti yuklendi: {len(train_df)} satir")
    print(f"Urun katalogu yuklendi: {len(items_df)} urun")

    # Hizli erisim sozlukleri
    category_dict = dict(zip(items_df['item_id'], items_df['category'].fillna("")))
    title_dict = dict(zip(items_df['item_id'], items_df['title'].fillna("")))
    product_dict = dict(zip(items_df['item_id'], items_df['product_text'].fillna("")))
    all_item_ids = items_df['item_id'].tolist()

    # --- 2. Yanlis Negatifleri Tespit Et ---
    print("\n--- ADIM 1: Yanlis Negatif Tespiti ---")
    risky_types = {'k3_tfidf_hard', 'k4_passage_tfidf', 'k5_dense_hard'}

    false_neg_indices = []
    risky_count = 0

    for idx, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Yanlis Negatif Tarama"):
        if row['type'] not in risky_types:
            continue

        risky_count += 1
        query = str(row['query']).strip().lower()
        item_id = row['item_id']

        if not query or len(query) < 2:
            continue

        # Yaprak kategoriyi (leaf category) al
        category_path = str(category_dict.get(item_id, "")).lower()
        if '/' in category_path:
            leaf_category = category_path.split('/')[-1].strip()
        else:
            leaf_category = category_path.strip()

        # Basligi al
        title = str(title_dict.get(item_id, "")).lower()

        is_false_negative = False

        # Kural 1: Sorgunun tamami yaprak kategoride alt metin olarak geciyor mu?
        # Ornek: "kask" -> yaprak kategori "motosiklet kaski" (kask in motosiklet kaski = True)
        if query in leaf_category:
            is_false_negative = True

        # Kural 2: Sorgunun tamami urun basliginda alt metin olarak geciyor mu?
        # Ornek: "dyson" -> baslik "dyson cinetic big ball..." (dyson in baslik = True)
        if not is_false_negative and query in title:
            is_false_negative = True

        # Kural 3 (Orijinal): Tum query kelimeleri yaprak kategoride geciyor mu?
        # Ornek: "motosiklet ayna" -> yaprak "motosiklet yan ayna" (her iki kelime de var)
        if not is_false_negative:
            query_words = query.split()
            if query_words and all(w in leaf_category for w in query_words):
                is_false_negative = True

        if is_false_negative:
            false_neg_indices.append(idx)

    print(f"Riskli katmanlardaki toplam satir: {risky_count}")
    print(f"Tespit edilen yanlis negatif: {len(false_neg_indices)}")

    # --- 3. Yanlis Negatifleri Cikar ---
    print("\n--- ADIM 2: Yanlis Negatifler Cikariliyor ---")

    # Silinen satirlarin sorgu bazli dagilimini hesapla (oran korumasi icin)
    removed_by_query = defaultdict(int)
    for idx in false_neg_indices:
        qid = train_df.at[idx, 'term_id']
        removed_by_query[qid] += 1

    # Satilari sil
    clean_df = train_df.drop(index=false_neg_indices).reset_index(drop=True)
    print(f"Silme sonrasi satir sayisi: {len(clean_df)}")

    # --- 4. Silinen Satirlarin Yerine Temiz Negatifler Ekle (Oran Korumasi) ---
    print("\n--- ADIM 3: Oran Korumasi - Eksik Negatifler Dolduruluyor ---")

    # Mevcut pozitif ciftleri topla (bunlari negatif yapmayacagiz)
    positive_pairs = set(zip(clean_df[clean_df['label'] == 1.0]['term_id'],
                             clean_df[clean_df['label'] == 1.0]['item_id']))

    # Her sorgu icin mevcut tum item_id'leri topla (duplicate onleme)
    existing_items_by_query = defaultdict(set)
    for row in clean_df.itertuples():
        existing_items_by_query[row.term_id].add(row.item_id)

    # Query sozlugu
    query_dict = dict(zip(clean_df['term_id'], clean_df['query']))

    backfill_rows = []
    total_backfill = 0

    for qid, removed_count in tqdm(removed_by_query.items(), desc="Negatif Doldurma"):
        q_text = query_dict.get(qid, "")
        used_iids = existing_items_by_query[qid]
        filled = 0

        while filled < removed_count:
            rand_iid = random.choice(all_item_ids)
            if rand_iid not in used_iids and (qid, rand_iid) not in positive_pairs:
                used_iids.add(rand_iid)
                backfill_rows.append({
                    'term_id': qid,
                    'item_id': rand_iid,
                    'query': q_text,
                    'product_text': product_dict.get(rand_iid, ""),
                    'label': 0.0,
                    'type': 'random_backfill'
                })
                filled += 1
                total_backfill += 1

    print(f"Eklenen yedek negatif: {total_backfill}")

    if backfill_rows:
        backfill_df = pd.DataFrame(backfill_rows)
        clean_df = pd.concat([clean_df, backfill_df], ignore_index=True)

    # --- 5. Label'lari Binary'ye Cevir ---
    print("\n--- ADIM 4: Label'lar Binary'ye Cevriliyor ---")
    clean_df['label'] = (clean_df['label'] == 1.0).astype(int)

    # --- 6. product_text Icindeki "unknown" Temizligi ---
    print("--- ADIM 5: 'unknown' Placeholder Temizligi ---")
    unknown_pattern = re.compile(r'\bunknown\b', re.IGNORECASE)
    unknown_count = clean_df['product_text'].str.contains(unknown_pattern, na=False).sum()
    clean_df['product_text'] = clean_df['product_text'].str.replace(
        unknown_pattern, '', regex=True
    ).str.replace(r'\s+', ' ', regex=True).str.strip()
    print(f"'unknown' iceren satirlar temizlendi: {unknown_count}")

    # --- 7. Karistir ve Kaydet ---
    clean_df = clean_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Son kontroller
    dups = clean_df.duplicated(subset=['term_id', 'item_id']).sum()
    n_pos = len(clean_df[clean_df['label'] == 1])
    n_neg = len(clean_df[clean_df['label'] == 0])

    print(f"\n{'='*55}")
    print(f"[OK] Mukerrer Kayit: {dups}")
    print(f"[OK] Toplam Satir: {len(clean_df)}")
    print(f"  Pozitif: {n_pos} | Negatif: {n_neg}")
    print(f"  Oran: 1:{n_neg // n_pos if n_pos > 0 else 'N/A'}")
    print(f"  Benzersiz Sorgu: {clean_df['term_id'].nunique()}")
    print(f"  Label Dagilimi: {dict(clean_df['label'].value_counts())}")
    print(f"  Type Dagilimi:")
    for t, c in clean_df['type'].value_counts().items():
        print(f"    {t}: {c}")
    print(f"{'='*55}")

    out_path = os.path.join(processed_dir, 'train_v2_clean.csv')
    clean_df.to_csv(out_path, index=False)
    print(f"[OK] Kaydedildi: {out_path}")

if __name__ == '__main__':
    main()
