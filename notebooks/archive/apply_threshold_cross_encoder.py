"""
Kaggle Trendyol 2026 - Hızlı Eşik Değeri Uygulayıcı (Threshold Applier)
Amaç: 'cross_encoder_raw_scores.csv' ham skorlarını yükler, belirtilen eşik değerine göre 
saniyeler içinde yeni bir submission dosyası üretir. Modeli tekrar çalıştırmaz!
"""

import os
import sys
import pandas as pd

def get_paths():
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=True)
        data_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
    except ImportError:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../data'))
        
    return {
        'scores_in': os.path.join(data_dir, 'cross_encoder_raw_scores.csv'),
        'sub_out': os.path.join(data_dir, 'submission_cross_encoder_optimized.csv')
    }

def main():
    # --- İSTEDİĞİNİZ EŞİK DEĞERİNİ BURAYA YAZIN ---
    THRESHOLD = 0.80 # Optimal threshold found in evaluation
    # ----------------------------------------------
    
    paths = get_paths()
    
    print(f"Eşik Değeri: {THRESHOLD}")
    print("Ham skorlar yükleniyor...")
    if not os.path.exists(paths['scores_in']):
        print(f"Hata: Ham skorlar bulunamadı ({paths['scores_in']}). Lütfen önce infer_cross_encoder_fast.py çalıştırın.")
        sys.exit(1)
        
    df = pd.read_csv(paths['scores_in'])
    
    print("Eşik değeri uygulanıyor...")
    df['prediction'] = (df['score'] > THRESHOLD).astype(int)
    
    print(f"Tahmin dosyası kaydediliyor: {paths['sub_out']}")
    df[['id', 'prediction']].to_csv(paths['sub_out'], index=False)
    
    print("\nTahmin Dağılımı:")
    print(df['prediction'].value_counts())
    print(f"Pozitif Oranı: %{(df['prediction'].mean() * 100):.2f}")
    print("\nYENİ DOSYA HAZIR!")

if __name__ == '__main__':
    main()
