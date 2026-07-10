"""
Kaggle Trendyol 2026 - Marka ve Kategori Duyarlı Gelişmiş Negatif Madenciliği
Amaç: 'train_final_ratio_1_3.csv' veri setini daha da iyileştirmek için e-ticarete özel
Marka Çeldiricisi (Brand-Busting) ve Kategori İçi İnce Çeldiricileri filtreler.
Sorguda marka geçtiğinde, aynı kategoriden farklı markalı ürünleri hard negative seçer.
"""

import os
import sys
import pandas as pd
import numpy as np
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
    os.makedirs(processed_dir, exist_ok=True)
        
    return {
        'items': os.path.join(data_dir, 'items_preprocessed.csv'),
        'terms': os.path.join(data_dir, 'terms.csv'),
        'train_pos': os.path.join(data_dir, 'train_positives.csv'),
        'ratio_1_3_in': os.path.join(processed_dir, 'train_final_ratio_1_3_clean.csv'),
        'out_advanced_1_3': os.path.join(processed_dir, 'train_final_ratio_1_3_advanced.csv')
    }

def extract_brand_dict(items_df):
    print("Marka sözlüğü çıkarılıyor...")
    # Boş olmayan ve çok kısa olmayan tüm markaları alalım
    brands = items_df['brand'].dropna().unique()
    brand_set = set()
    for b in brands:
        b_clean = str(b).strip().lower()
        if len(b_clean) > 1:
            brand_set.add(b_clean)
    return brand_set

def main():
    paths = get_paths()
    
    print("Veriler yükleniyor...")
    if not os.path.exists(paths['items']) or not os.path.exists(paths['train_pos']):
        print("Hata: Gerekli kaynak veri dosyaları bulunamadı!")
        sys.exit(1)
        
    items_df = pd.read_csv(paths['items'])
    train_pos = pd.read_csv(paths['train_pos'])
    ratio_1_3_df = pd.read_csv(paths['ratio_1_3_in'])
    terms_df = pd.read_csv(paths['terms'])
    
    # Sorgu metinlerine hızlı erişim sözlüğü
    query_dict = dict(zip(terms_df['term_id'], terms_df['query']))
    
    # Ürün özelliklerine hızlı erişim
    product_dict = dict(zip(items_df['item_id'], items_df['product_text']))
    product_brand_dict = dict(zip(items_df['item_id'], items_df['brand'].fillna("").astype(str).str.lower()))
    
    # Kategori hiyerarşisi oluşturma
    # Her kategori altındaki ürünleri gruplayalım
    print("Kategori hiyerarşisi haritalandırılıyor...")
    category_products = defaultdict(list)
    for row in items_df.itertuples():
        cat = str(row.category).strip().lower()
        category_products[cat].append(row.item_id)
        
    # Pozitif çiftlerin eşleşmesi
    positive_pairs = set(zip(train_pos['term_id'], train_pos['item_id']))
    
    # Sorgu bazlı pozitif ürünleri gruplayalım
    print("Pozitifler sorgulara göre gruplanıyor...")
    query_positives = defaultdict(list)
    for row in train_pos.itertuples():
        query_positives[row.term_id].append((row.item_id, product_dict.get(row.item_id, ""), query_dict.get(row.term_id, "")))
        
    pos_items_by_query = defaultdict(set)
    for qid, iid in positive_pairs:
        pos_items_by_query[qid].add(iid)
        
    # Marka sözlüğü
    brand_set = extract_brand_dict(items_df)
        
    # Mevcut 1:3 oran setindeki negatif adayları sorgulara göre gruplayalım
    print("Mevcut negatif havuzu sorgulara göre ayrıştırılıyor...")
    existing_negatives = defaultdict(list)
    for row in tqdm(ratio_1_3_df.itertuples(), total=len(ratio_1_3_df), desc="Negatifleri Oku"):
        if row.label < 1.0:
            existing_negatives[row.term_id].append((row.item_id, row.label, row.type))
            
    # Her sorgu için marka araması
    print("\nSorgulardaki markalar analiz ediliyor ve Brand-Buster madenciliği yapılıyor...")
    advanced_rows = []
    
    for qid, pos_list in tqdm(query_positives.items(), desc="Gelişmiş Madencilik"):
        # 1. Pozitifleri ekle
        q_text = ""
        pos_iids = set()
        for pos_iid, pos_text, q_txt in pos_list:
            q_text = q_txt
            pos_iids.add(pos_iid)
            advanced_rows.append({
                'term_id': qid, 'item_id': pos_iid, 'query': q_text,
                'product_text': pos_text, 'label': 1.0, 'type': 'positive'
            })
            
        # Sorgu içindeki kelimeleri analiz et ve marka var mı bak
        words = q_text.lower().split()
        detected_brand = None
        for w in words:
            if w in brand_set:
                detected_brand = w
                break
                
        # Bu sorgu için seçeceğimiz negatif aday listesi
        selected_negatives = []
        
        # 1. ADIM: Eğer marka tespit edildiyse Marka Çeldiricisi (Brand-Busting) ekleyelim
        if detected_brand:
            pos_cat = ""
            first_pos_iid = pos_list[0][0]
            for cat_key in category_products:
                if first_pos_iid in category_products[cat_key]:
                    pos_cat = cat_key
                    break
                    
            if pos_cat:
                cat_candidates = category_products[pos_cat]
                brand_busters = []
                for cand_iid in cat_candidates:
                    cand_brand = product_brand_dict.get(cand_iid, "")
                    if cand_brand and cand_brand != detected_brand and cand_iid not in pos_iids:
                        brand_busters.append(cand_iid)
                        
                if brand_busters:
                    # En fazla pozitif sayısı kadar marka çeldiricisi ekle
                    num_busters = min(len(pos_list), len(brand_busters))
                    selected_busters = random.sample(brand_busters, num_busters)
                    for buster_iid in selected_busters:
                        selected_negatives.append((buster_iid, 0.05, 'brand_buster_hard'))
                        
        # 2. ADIM: Geri kalan boşlukları mevcut E5 Dinamik ve TF-IDF negatifleriyle doldur
        needed = len(pos_list) * 3
        candidates = existing_negatives.get(qid, [])
        candidates_sorted = sorted(candidates, key=lambda x: x[1], reverse=True)
        
        for cand_iid, label, neg_type in candidates_sorted:
            if cand_iid not in pos_iids and cand_iid not in [x[0] for x in selected_negatives]:
                selected_negatives.append((cand_iid, label, neg_type))
            if len(selected_negatives) >= needed:
                break
                
        # 3. ADIM: Hala eksikse kolay negatiflerle tamamla
        if len(selected_negatives) < needed:
            used_iids = pos_iids | {c[0] for c in selected_negatives}
            while len(selected_negatives) < needed:
                rand_iid = random.choice(all_item_ids)
                if rand_iid not in used_iids:
                    selected_negatives.append((rand_iid, 0.0, 'random_easy_pad'))
                    used_iids.add(rand_iid)
                    
        # Negatifleri ekle
        for neg_iid, label, neg_type in selected_negatives[:needed]:
            advanced_rows.append({
                'term_id': qid, 'item_id': neg_iid, 'query': q_text,
                'product_text': product_dict.get(neg_iid, ""), 'label': label, 'type': neg_type
            })
            
    # DataFrame oluştur ve karıştır
    out_df = pd.DataFrame(advanced_rows)
    out_df = out_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Hızlı Kontrol
    dups = out_df.duplicated(subset=['term_id', 'item_id']).sum()
    print(f"\n✓ Kontrol - Mükerrer Kayıt Sayısı: {dups}")
    print(f"✓ Toplam Satır: {len(out_df)} (Pozitif: {len(train_pos)} | Negatif: {len(train_pos)*3})")
    
    out_df.to_csv(paths['out_advanced_1_3'], index=False)
    print(f"✓ GELİŞMİŞ VERİ SETİ BAŞARIYLA ÜRETİLDİ VE KAYDEDİLDİ: {paths['out_advanced_1_3']}")

if __name__ == '__main__':
    main()
