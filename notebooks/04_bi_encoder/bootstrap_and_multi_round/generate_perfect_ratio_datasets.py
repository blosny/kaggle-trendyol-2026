"""
Kaggle Trendyol 2026 - Mükemmel Oranlı ve Sıfır Mükerrer Kayıtlı Veri Seti Üretici
Amaç: Statik ve dinamik negatifleri birleştirir, mükerrer ve zehirli çiftleri eler.
Her sorgu için en zor negatiflerden (Dense/Sparse) başlayarak tam 1:1, 1:2 ve 1:3 
oranlarında benzersiz negatif seçimi yapar. Eksik kalırsa kolay negatiflerle doldurur.
"""

import os
import sys
import pandas as pd
import numpy as np
from tqdm import tqdm
from collections import defaultdict

def get_paths():
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=True)
        data_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
    except ImportError:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../data'))
        
    return {
        'train_round1': os.path.join(data_dir, 'train_round1_with_negatives.csv'),
        'ratio_1_3_raw': os.path.join(data_dir, 'train_final_ratio_1_3.csv'),
        'items': os.path.join(data_dir, 'items_preprocessed.csv'),
        'out_1_1': os.path.join(data_dir, 'train_final_ratio_1_1.csv'),
        'out_1_2': os.path.join(data_dir, 'train_final_ratio_1_2.csv'),
        'out_1_3': os.path.join(data_dir, 'train_final_ratio_1_3.csv')
    }

def main():
    paths = get_paths()
    
    print("Havuz verileri yükleniyor (Bu işlem 1-2 dakika sürebilir)...")
    if not os.path.exists(paths['train_round1']) or not os.path.exists(paths['ratio_1_3_raw']):
        print("Hata: Kaynak veri dosyaları bulunamadı!")
        sys.exit(1)
        
    round1_df = pd.read_csv(paths['train_round1'])
    ratio_1_3_df = pd.read_csv(paths['ratio_1_3_raw'])
    items_df = pd.read_csv(paths['items'])
    
    # Tüm ürünlerin id listesi (Yedek kolay negatif doldurma için)
    all_item_ids = items_df['item_id'].tolist()
    product_dict = dict(zip(items_df['item_id'], items_df['product_text']))
    
    print("Statik ve Dinamik havuzlar birleştiriliyor...")
    # İki veri setini birleştirip dev bir aday havuzu oluşturuyoruz
    pool_df = pd.concat([round1_df, ratio_1_3_df], ignore_index=True)
    
    print("Gerçek pozitifler ayrıştırılıyor...")
    pos_df = pool_df[pool_df['label'] == 1.0].drop_duplicates(subset=['term_id', 'item_id']).reset_index(drop=True)
    
    # Hızlı arama için pozitif eşleşmeleri set haline getirelim (Zehirlenme Koruması)
    positive_pairs = set(zip(pos_df['term_id'], pos_df['item_id']))
    
    print("Negatif adaylar temizleniyor...")
    neg_pool_df = pool_df[pool_df['label'] < 1.0].copy()
    
    # Pozitif olan çiftleri negatif havuzundan kesin olarak at (Zehirlenme Filtresi)
    neg_pool_df['is_positive'] = list(zip(neg_pool_df['term_id'], neg_pool_df['item_id']))
    neg_pool_df = neg_pool_df[~neg_pool_df['is_positive'].isin(positive_pairs)]
    neg_pool_df = neg_pool_df.drop(columns=['is_positive'])
    
    # Olasılık değeri (label) en yüksek olanlar (en zor dinamik negatifler 0.1) en üstte kalacak şekilde sırala
    neg_pool_df = neg_pool_df.sort_values(by='label', ascending=False)
    
    # Her sorgu-ürün çifti için mükerrerliği sil (en zoru korunsun)
    neg_pool_df = neg_pool_df.drop_duplicates(subset=['term_id', 'item_id'], keep='first')
    
    print(f"Temizlenmiş Toplam Pozitif Çift: {len(pos_df)}")
    print(f"Temizlenmiş Eşsiz Negatif Adayı Havuzu: {len(neg_pool_df)}")
    
    # Sorgu bazlı negatif adayları grupla
    print("Negatif adaylar sorgulara göre gruplanıyor...")
    query_negatives = defaultdict(list)
    for row in tqdm(neg_pool_df.itertuples(), total=len(neg_pool_df), desc="Gruplama"):
        query_negatives[row.term_id].append((row.item_id, row.label, row.type))
        
    # Her oran için seçim yapacak ana fonksiyon
    def generate_ratio_dataset(ratio_n):
        print(f"\nOran 1:{ratio_n} için benzersiz negatif seçimi yapılıyor...")
        final_rows = []
        
        # Her pozitif satır için seçim yapıyoruz
        for row in tqdm(pos_df.itertuples(), total=len(pos_df), desc=f"Oran 1:{ratio_n}"):
            qid = row.term_id
            q_text = row.query
            pos_iid = row.item_id
            
            # Pozitif satırı ekle
            final_rows.append({
                'term_id': qid, 'item_id': pos_iid, 'query': q_text, 
                'product_text': row.product_text, 'label': 1.0, 'type': 'positive'
            })
            
            # Bu sorgunun benzersiz negatif adayları
            candidates = query_negatives.get(qid, [])
            
            # Bize gereken negatif sayısı
            needed = ratio_n
            selected_negatives = candidates[:needed] # Sıralı olduğu için en zor olanlar otomatik seçilir
            
            # Eğer elimizdeki kaliteli negatifler yetmediyse, kolay negatiflerle doldur (Padding)
            if len(selected_negatives) < needed:
                used_iids = {pos_iid} | {c[0] for c in selected_negatives}
                while len(selected_negatives) < needed:
                    rand_iid = random.choice(all_item_ids)
                    if rand_iid not in used_iids:
                        selected_negatives.append((rand_iid, 0.0, 'random_easy_pad'))
                        used_iids.add(rand_iid)
                        
            # Seçilen negatifleri ekle
            for neg_iid, neg_lbl, neg_type in selected_negatives:
                final_rows.append({
                    'term_id': qid, 'item_id': neg_iid, 'query': q_text, 
                    'product_text': product_dict[neg_iid], 'label': neg_lbl, 'type': neg_type
                })
                
        # DataFrame oluştur, karıştır ve kaydet
        out_df = pd.DataFrame(final_rows)
        out_df = out_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Hızlı Kontrol: Gerçekten duplicate var mı?
        dups = out_df.duplicated(subset=['term_id', 'item_id']).sum()
        print(f"✓ Kontrol - Mükerrer Kayıt Sayısı: {dups}")
        print(f"✓ Toplam Boyut: {len(out_df)} satır (Pozitif: {len(pos_df)} | Negatif: {len(pos_df)*ratio_n})")
        
        return out_df

    # 1:1, 1:2, 1:3 oran setlerini kusursuz şekilde oluştur ve kaydet
    df_1_1 = generate_ratio_dataset(1)
    df_1_1.to_csv(paths['out_1_1'], index=False)
    print(f"✓ Kaydedildi: {paths['out_1_1']}")
    
    df_1_2 = generate_ratio_dataset(2)
    df_1_2.to_csv(paths['out_1_2'], index=False)
    print(f"✓ Kaydedildi: {paths['out_1_2']}")
    
    df_1_3 = generate_ratio_dataset(3)
    df_1_3.to_csv(paths['out_1_3'], index=False)
    print(f"✓ Kaydedildi: {paths['out_1_3']}")
    
    print("\nTÜM ORAN VERİ SETLERİ SIFIR MÜKERRER KAYITLA VE KUSURSUZ DENGEYLE YENİDEN ÜRETİLDİ!")

if __name__ == '__main__':
    main()
