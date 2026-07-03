"""
Kaggle Trendyol 2026 - Adım 1: Ürün Metin Temsillerinin Dondurulması
Amaç: Eksik (unknown) cinsiyet ve yaş grubu bilgilerini başlıktaki kelimelerden regex ile kurtarır.
Daha sonra Marka + Başlık + [Kategori Ağacı] + (Cinsiyet-Yaş) + Özellikler 
formatında vektörize birleştirme yaparak `items_preprocessed.csv` dosyasını oluşturur.
"""

import os
import re
import time
import pandas as pd
import numpy as np

def get_paths():
    try:
        from google.colab import drive
        print("Google Colab ortamı tespit edildi. Drive mount ediliyor...")
        drive.mount('/content/drive', force_remount=True)
        data_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
    except ImportError:
        print("Yerel (Local) çalışma ortamı tespit edildi.")
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../data'))
        
    return {
        'items': os.path.join(data_dir, 'items.csv'),
        'items_out': os.path.join(data_dir, 'items_preprocessed.csv')
    }

def clean_and_format_attributes(attr_str):
    if pd.isna(attr_str) or str(attr_str).strip() == "":
        return ""
    try:
        # Örnek format: "Renk: Siyah, Beden: M"
        import ast
        attr_dict = ast.literal_eval(attr_str)
        if isinstance(attr_dict, dict):
            return " ".join([f"{k}: {v}" for k, v in attr_dict.items()])
    except:
        return str(attr_str).replace('"', '').replace('{', '').replace('}', '')
    return str(attr_str)

def main():
    paths = get_paths()
    print("Items veri seti yükleniyor...")
    if not os.path.exists(paths['items']):
        print(f"HATA: {paths['items']} bulunamadı!")
        return
        
    start_time = time.time()
    df = pd.read_csv(paths['items'])
    print(f"Toplam {len(df)} ürün yüklendi.")
    
    # 1. Unknown Değerleri Kurtarma (Recovery)
    print("\nEksik 'gender' ve 'age_group' verileri kurtarılıyor...")
    df['name_lower'] = df['title'].str.lower().fillna('')
    
    # Kadın/Erkek kuralları
    kadın_keywords = r'\b(kadın|kadin|bayan|kız|kiz)\b'
    erkek_keywords = r'\b(erkek|bay)\b'
    
    unisex_gender_mask = df['name_lower'].str.contains(kadın_keywords, regex=True) & df['name_lower'].str.contains(erkek_keywords, regex=True)
    kadın_mask = df['name_lower'].str.contains(kadın_keywords, regex=True) & ~unisex_gender_mask
    erkek_mask = df['name_lower'].str.contains(erkek_keywords, regex=True) & ~unisex_gender_mask
    
    df.loc[(df['gender'] == 'unknown') & kadın_mask, 'gender'] = 'kadın'
    df.loc[(df['gender'] == 'unknown') & erkek_mask, 'gender'] = 'erkek'
    df.loc[(df['gender'] == 'unknown') & unisex_gender_mask, 'gender'] = 'unisex'
    
    # Yaş grubu kuralları
    bebek_keywords = r'\b(bebek|baby)\b'
    cocuk_keywords = r'\b(çocuk|cocuk|kız çocuk|erkek çocuk)\b'
    
    bebek_mask = df['name_lower'].str.contains(bebek_keywords, regex=True)
    cocuk_mask = df['name_lower'].str.contains(cocuk_keywords, regex=True)
    
    df.loc[(df['age_group'] == 'unknown') & bebek_mask, 'age_group'] = 'bebek'
    df.loc[(df['age_group'] == 'unknown') & cocuk_mask, 'age_group'] = 'çocuk'
    
    # 2. String Formatlama (Vektörize)
    print("Ürün metinleri vektörize olarak birleştiriliyor...")
    
    # Null değerleri doldurma
    brand = df['brand'].fillna('Belirtilmemiş Marka')
    name = df['title'].fillna('')
    category = df['category'].fillna('')
    gender = df['gender'].replace('unknown', 'Belirtilmemiş Cinsiyet')
    age = df['age_group'].replace('unknown', 'Belirtilmemiş Yaş')
    
    # Attributes işleme
    print("Öznitelikler (Attributes) temizleniyor...")
    # pandas vectorization for performance
    attributes = df['attributes'].fillna('').apply(clean_and_format_attributes)
    
    # Format: Marka Ürün Adı [Kategori] (Cinsiyet - Yaş Grubu) Öznitelikler
    df['product_text'] = brand + " " + name + " [" + category + "] (" + gender + " - " + age + ") " + attributes
    df['product_text'] = df['product_text'].str.replace(r'\s+', ' ', regex=True).str.strip()
    
    df.drop(columns=['name_lower'], inplace=True)
    
    print("Dosya diske yazılıyor...")
    df.to_csv(paths['items_out'], index=False)
    
    elapsed = time.time() - start_time
    print(f"İşlem {elapsed:.1f} saniyede başarıyla tamamlandı!")
    print(f"Çıktı kaydedildi: {paths['items_out']}")

if __name__ == '__main__':
    main()
