"""
Kaggle Trendyol 2026 - Gelişmiş Veri Seti Duplicate Düzeltici
Amaç: 1 saat 15 dakikada üretilen 'train_final_ratio_1_3_advanced.csv' dosyasını yükler,
sorgu bazında mükerrerleri siler, eksik kalan yerleri benzersiz kolay negatiflerle tamamlar.
Böylece modeli tekrar çalıştırmaya gerek kalmadan 10 saniyede sıfır duplicate veri seti üretir.
"""

import os
import sys
import pandas as pd
import random
from tqdm import tqdm
from collections import defaultdict

def get_paths():
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=True)
        data_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
    except ImportError:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../data'))
        
    processed_dir = os.path.join(data_dir, 'processed')
    return {
        'items': os.path.join(data_dir, 'items_preprocessed.csv'),
        'adv_in': os.path.join(processed_dir, 'train_final_ratio_1_3_advanced.csv'),
        'adv_out': os.path.join(processed_dir, 'train_final_ratio_1_3_advanced_clean.csv')
    }

def main():
    paths = get_paths()
    
    print("Veri setleri yükleniyor...")
    if not os.path.exists(paths['adv_in']) or not os.path.exists(paths['items']):
        print("Hata: Kaynak dosyalar bulunamadı!")
        sys.exit(1)
        
    adv_df = pd.read_csv(paths['adv_in'])
    items_df = pd.read_csv(paths['items'])
    
    product_dict = dict(zip(items_df['item_id'], items_df['product_text']))
    all_item_ids = items_df['item_id'].tolist()
    
    print("Mevcut pozitifler ve negatifler sorgulara göre ayrıştırılıyor...")
    pos_by_query = defaultdict(list)
    neg_by_query = defaultdict(list)
    
    for row in tqdm(adv_df.itertuples(), total=len(adv_df), desc="Veri Oku"):
        qid = row.term_id
        iid = row.item_id
        q_text = row.query
        p_text = row.product_text
        lbl = row.label
        neg_type = row.type
        
        if lbl == 1.0:
            pos_by_query[qid].append((iid, p_text, q_text))
        else:
            neg_by_query[qid].append((iid, lbl, neg_type))
            
    print("\nMükerrerlikler temizleniyor ve tam 1:3 oranına tamamlanıyor...")
    final_rows = []
    
    for qid, pos_list in tqdm(pos_by_query.items(), desc="Temizleme & Tamamlama"):
        # Pozitifleri ekle (drop duplicates)
        unique_pos_iids = set()
        q_text = ""
        for pos_iid, pos_text, q_txt in pos_list:
            q_text = q_txt
            if pos_iid not in unique_pos_iids:
                unique_pos_iids.add(pos_iid)
                final_rows.append({
                    'term_id': qid, 'item_id': pos_iid, 'query': q_text,
                    'product_text': pos_text, 'label': 1.0, 'type': 'positive'
                })
                
        # Gereken benzersiz negatif sayısı = Pozitif sayısı * 3
        needed = len(unique_pos_iids) * 3
        
        # Negatifleri al ve duplicate olanları ellemek için set kullan
        candidates = neg_by_query.get(qid, [])
        unique_negatives = []
        seen_neg_iids = set()
        
        # E5 dinamik olanlar üstte olacak şekilde (label azalan) sıralı zaten, eşsiz olanları seç
        for neg_iid, neg_lbl, neg_type in candidates:
            if neg_iid not in unique_pos_iids and neg_iid not in seen_neg_iids:
                seen_neg_iids.add(neg_iid)
                unique_negatives.append((neg_iid, neg_lbl, neg_type))
                
        selected_negatives = unique_negatives[:needed]
        
        # Eğer sayı yetmediyse benzersiz kolay negatiflerle tamamla
        if len(selected_negatives) < needed:
            used_iids = unique_pos_iids | {x[0] for x in selected_negatives}
            while len(selected_negatives) < needed:
                rand_iid = random.choice(all_item_ids)
                if rand_iid not in used_iids:
                    selected_negatives.append((rand_iid, 0.0, 'random_easy_pad'))
                    used_iids.add(rand_iid)
                    
        # Negatifleri ekle
        for neg_iid, neg_lbl, neg_type in selected_negatives:
            final_rows.append({
                'term_id': qid, 'item_id': neg_iid, 'query': q_text,
                'product_text': product_dict[neg_iid], 'label': neg_lbl, 'type': neg_type
            })
                
    # DataFrame oluştur, karıştır ve kaydet
    out_df = pd.DataFrame(final_rows)
    out_df = out_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Mükerrerlik Kontrolü
    dups = out_df.duplicated(subset=['term_id', 'item_id']).sum()
    print(f"\n✓ Kontrol - Mükerrer Kayıt Sayısı: {dups}")
    print(f"✓ Toplam Satır: {len(out_df)} satır (Pozitif: {len(out_df[out_df['label']==1.0])} | Negatif: {len(out_df[out_df['label']<1.0])})")
    
    out_df.to_csv(paths['adv_out'], index=False)
    print(f"✓ GELİŞMİŞ VERİ SETİ KUSURSUZ ŞEKİLDE DUPLICATELERDEN TEMİZLENDİ VE SIFIR DUPLICATE İLE KAYDEDİLDİ: {paths['adv_out']}")

if __name__ == '__main__':
    main()
