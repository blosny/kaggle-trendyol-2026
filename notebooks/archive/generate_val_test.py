"""
Test/Doğrulama Veri Seti Üretici (Lokal)
val_positives.csv'den yola çıkarak, Kaggle test dağılımını simüle eden
1:15 oranlı (pozitif:negatif) sıfır mükerrer doğrulama seti üretir.
"""

import os
import pandas as pd
import random
from tqdm import tqdm
from collections import defaultdict

def main():
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data'))
    processed_dir = os.path.join(data_dir, 'processed')
    os.makedirs(processed_dir, exist_ok=True)

    print("Veriler yükleniyor (items_preprocessed.csv büyük dosya, 1-2 dk sürebilir)...")
    val_pos = pd.read_csv(os.path.join(data_dir, 'val_positives.csv'))
    terms_df = pd.read_csv(os.path.join(data_dir, 'terms.csv'))
    items_df = pd.read_csv(os.path.join(data_dir, 'items_preprocessed.csv'),
                           usecols=['item_id', 'product_text'])

    query_dict = dict(zip(terms_df['term_id'], terms_df['query']))
    product_dict = dict(zip(items_df['item_id'], items_df['product_text']))
    all_item_ids = items_df['item_id'].tolist()

    # Sorgu bazlı pozitif grupları oluştur
    print("Pozitifler sorgulara göre gruplanıyor...")
    query_positives = defaultdict(list)
    for row in val_pos.itertuples():
        query_positives[row.term_id].append(row.item_id)

    # Eğitim setindeki pozitif çiftleri de yükle (negatif seçerken bunlardan kaçınmak için)
    train_pos = pd.read_csv(os.path.join(data_dir, 'train_positives.csv'))
    all_positive_pairs = set(zip(val_pos['term_id'], val_pos['item_id']))
    all_positive_pairs.update(zip(train_pos['term_id'], train_pos['item_id']))

    RATIO = 15
    final_rows = []

    print(f"\nOran 1:{RATIO} ile test negatiflerinin üretimi başlıyor...")
    for qid, pos_iids in tqdm(query_positives.items(), desc="Test Seti Üretimi"):
        q_text = query_dict.get(qid, "")
        pos_set = set(pos_iids)

        # Pozitifleri ekle
        for pos_iid in pos_iids:
            final_rows.append({
                'term_id': qid, 'item_id': pos_iid, 'query': q_text,
                'product_text': product_dict.get(pos_iid, ""),
                'label': 1, 'type': 'positive'
            })

        # Negatif sayısı = pozitif sayısı * oran
        needed = len(pos_iids) * RATIO
        selected = set()

        while len(selected) < needed:
            rand_iid = random.choice(all_item_ids)
            # Aynı sorgu için pozitif olan veya zaten seçilen bir ürünü tekrar seçme
            if rand_iid not in pos_set and rand_iid not in selected:
                # Hem train hem val'deki gerçek pozitif çiftleri negatif yapma
                if (qid, rand_iid) not in all_positive_pairs:
                    selected.add(rand_iid)

        for neg_iid in selected:
            final_rows.append({
                'term_id': qid, 'item_id': neg_iid, 'query': q_text,
                'product_text': product_dict.get(neg_iid, ""),
                'label': 0, 'type': 'random_negative'
            })

    out_df = pd.DataFrame(final_rows)
    out_df = out_df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Kontroller
    dups = out_df.duplicated(subset=['term_id', 'item_id']).sum()
    n_pos = len(out_df[out_df['label'] == 1])
    n_neg = len(out_df[out_df['label'] == 0])

    print(f"\n{'='*50}")
    print(f"[OK] Mukerrer Kayit: {dups}")
    print(f"[OK] Toplam Satir: {len(out_df)}")
    print(f"  Pozitif: {n_pos} | Negatif: {n_neg}")
    print(f"  Oran: 1:{n_neg // n_pos}")
    print(f"  Benzersiz Sorgu: {out_df['term_id'].nunique()}")
    print(f"{'='*50}")

    out_path = os.path.join(processed_dir, 'val_test_1_15.csv')
    out_df.to_csv(out_path, index=False)
    print(f"[OK] Kaydedildi: {out_path}")

if __name__ == '__main__':
    main()
