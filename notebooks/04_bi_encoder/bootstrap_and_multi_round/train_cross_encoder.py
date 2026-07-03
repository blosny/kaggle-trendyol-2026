"""
Kaggle Trendyol 2026 - Cross-Encoder Model Eğitimi (Ratio 1:3)
Amaç: 'train_final_ratio_1_3.csv' veri setini kullanarak dbmdz/bert-base-turkish-cased
modelini Cross-Encoder olarak eğitir.
*A100 GPU OPTİMİZASYONU: FP16 (AMP) ve büyük batch size kullanır.*
"""

import os
import sys
import subprocess
import pandas as pd
import torch

try:
    import sentence_transformers
except ImportError:
    print("sentence-transformers kütüphanesi yükleniyor...")
    subprocess.run(["pip", "install", "-q", "sentence-transformers", "pandas"], check=True)

from sentence_transformers.cross_encoder import CrossEncoder
from sentence_transformers import InputExample
from torch.utils.data import DataLoader

def get_paths():
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=True)
        data_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
        model_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/models'
    except ImportError:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../data'))
        model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../models'))
        
    return {
        'train_data': os.path.join(data_dir, 'train_final_ratio_1_3.csv'),
        'model_save': os.path.join(model_dir, 'cross-encoder-e5-ratio-1-3')
    }

def main():
    paths = get_paths()
    
    print("Eğitim verisi yükleniyor...")
    if not os.path.exists(paths['train_data']):
        print(f"Hata: {paths['train_data']} bulunamadı!")
        print("Lütfen önce mine_dynamic_negatives.py çalıştırın.")
        sys.exit(1)
        
    train_df = pd.read_csv(paths['train_data'])
    print(f"Toplam Veri Sayısı: {len(train_df)}")
    
    print("InputExample'lar oluşturuluyor...")
    train_samples = []
    
    # Cross-Encoder için prefix (query: / passage:) eklemiyoruz, ham metinleri veriyoruz.
    for _, row in train_df.iterrows():
        train_samples.append(
            InputExample(
                texts=[str(row['query']), str(row['product_text'])],
                label=float(row['label'])
            )
        )
        
    print(f"Hazırlanan örnek sayısı: {len(train_samples)}")
    
    # A100 GPU için batch_size = 256
    batch_size = 256
    train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=batch_size)
    
    # Model yükleniyor
    base_model = 'dbmdz/bert-base-turkish-cased'
    print(f"Model yükleniyor ({base_model})...")
    
    # num_labels=1 ve sigmoid aktivasyonu ile 0-1 arası benzerlik skoru döndürür
    model = CrossEncoder(base_model, num_labels=1, max_length=192, device="cuda" if torch.cuda.is_available() else "cpu")
    
    num_epochs = 1
    warmup_steps = int(len(train_dataloader) * num_epochs * 0.1)
    
    print("\n" + "="*50)
    print("CROSS-ENCODER MODEL EĞİTİMİ BAŞLIYOR...")
    print("="*50)
    
    model.fit(
        train_dataloader=train_dataloader,
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        output_path=paths['model_save'],
        show_progress_bar=True,
        use_amp=True # A100 için FP16 (AMP)
    )
    
    # OPTİMİZASYON: Kaydetme garantisi için manuel save
    print("Model klasörü manuel olarak kaydediliyor...")
    model.save(paths['model_save'])
    
    # Drive senkronizasyonunu buluta aktarılana kadar zorlayalım
    try:
        from google.colab import drive
        print("Google Drive senkronizasyonu yapılıyor (Lütfen bekleyin)...")
        drive.flush_and_unmount()
        print("Drive başarıyla senkronize edildi ve bağlantısı güvenle kapatıldı!")
    except Exception as e:
        print(f"Drive senkronizasyon uyarısı: {e}")
        
    print(f"\nModel başarıyla eğitildi ve kaydedildi: {paths['model_save']}")

if __name__ == '__main__':
    main()
