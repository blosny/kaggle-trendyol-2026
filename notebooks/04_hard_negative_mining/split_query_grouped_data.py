"""
Kaggle Trendyol 2026 - Adım 0: Sorgu Gruplu (Query-Grouped) Validation Split
Amaç: Pozitif çiftleri sorgu bazında (term_id) gruplayarak %85 Train, %10 Dev ve %5 Test olarak böler.
Sorguların bölünmesi, eğitim ve doğrulama setleri arasında hiçbir sorgu sızıntısı 
(query leakage) olmamasını garanti eder.
"""

import os
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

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
        'pairs': os.path.join(data_dir, 'training_pairs.csv'),
        'train_out': os.path.join(data_dir, 'train_positives.csv'),
        'dev_out': os.path.join(data_dir, 'dev_positives.csv'),
        'test_out': os.path.join(data_dir, 'test_positives.csv')
    }

def main():
    paths = get_paths()
    
    # 1. Orijinal Pozitif Çiftleri Yükle
    print(f"Pozitif çiftler yükleniyor: {paths['pairs']}")
    if not os.path.exists(paths['pairs']):
        print(f"Hata: {paths['pairs']} bulunamadı! Veri setinin doğru konumda olduğundan emin olun.")
        sys.exit(1)
        
    pairs_df = pd.read_csv(paths['pairs'])
    print(f"Yüklenen Toplam Pozitif Çift Sayısı: {len(pairs_df)}")
    
    if 'label' not in pairs_df.columns:
        pairs_df['label'] = 1
        
    # 2. Sorgu (term_id) Bazlı Gruplu Bölünme
    # Sızıntıyı önlemek için sorguları ayırıyoruz, çiftleri değil!
    unique_terms = pairs_df['term_id'].unique()
    print(f"Toplam benzersiz sorgu sayısı: {len(unique_terms)}")
    
    # %85 Train, %15 Geçici Val
    train_terms, val_temp_terms = train_test_split(unique_terms, test_size=0.15, random_state=42)
    # %15'lik geçici kısmı: %10 Dev, %5 Test olarak bölüyoruz (oran 2/3 ve 1/3)
    dev_terms, test_terms = train_test_split(val_temp_terms, test_size=1/3, random_state=42)
    
    train_terms_set = set(train_terms)
    dev_terms_set = set(dev_terms)
    test_terms_set = set(test_terms)
    
    # Çiftleri ayır
    train_df = pairs_df[pairs_df['term_id'].isin(train_terms_set)]
    dev_df = pairs_df[pairs_df['term_id'].isin(dev_terms_set)]
    test_df = pairs_df[pairs_df['term_id'].isin(test_terms_set)]
    
    print("\n--- BÖLÜNME ÖZETİ (SORGU BAZLI) ---")
    print(f"Eğitim Seti (Train Positives): {len(train_df)} satır ({len(train_df)/len(pairs_df)*100:.1f}%) | {len(train_terms)} benzersiz sorgu")
    print(f"Geliştirme Seti (Dev/Val Positives): {len(dev_df)} satır ({len(dev_df)/len(pairs_df)*100:.1f}%) | {len(dev_terms)} benzersiz sorgu")
    print(f"Kilitli Kontrol Seti (Test Positives): {len(test_df)} satır ({len(test_df)/len(pairs_df)*100:.1f}%) | {len(test_terms)} benzersiz sorgu")
    
    # Sızıntı kontrolü
    assert len(set(train_df['term_id']).intersection(set(dev_df['term_id']))) == 0, "Hata: Train ve Dev arasında sorgu sızıntısı var!"
    assert len(set(train_df['term_id']).intersection(set(test_df['term_id']))) == 0, "Hata: Train ve Test arasında sorgu sızıntısı var!"
    assert len(set(dev_df['term_id']).intersection(set(test_df['term_id']))) == 0, "Hata: Dev ve Test arasında sorgu sızıntısı var!"
    print("Sızıntı kontrolü: BAŞARILI (Herhangi bir sorgu çakışması tespit edilmedi).")
    
    # 3. Dosyaları Kaydet
    print(f"\nDosyalar kaydediliyor...")
    train_df.to_csv(paths['train_out'], index=False)
    dev_df.to_csv(paths['dev_out'], index=False)
    test_df.to_csv(paths['test_out'], index=False)
    
    print(f"Kaydedildi:\n  - {paths['train_out']}\n  - {paths['dev_out']}\n  - {paths['test_out']}")
    print("Sorgu gruplu bölünme başarıyla tamamlandı!")

if __name__ == '__main__':
    main()
