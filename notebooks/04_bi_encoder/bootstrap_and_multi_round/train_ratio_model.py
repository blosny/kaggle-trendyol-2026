"""
Kaggle Trendyol 2026 - Oran Seti (Ratio Experiments) Eğitim Scripti
Amaç: Belirlenen RATIO değerine göre (1:1, 1:2 veya 1:3) dinamik olarak 
ilgili eğitim setini yükler ve E5 modelini eğitir.
"""

import os
import sys
import subprocess
import pandas as pd
import torch

try:
    from sentence_transformers import SentenceTransformer, InputExample, losses
    from torch.utils.data import DataLoader
except ImportError:
    print("Gerekli kütüphaneler yükleniyor...")
    subprocess.run(["pip", "install", "-q", "sentence-transformers", "pandas"], check=True)
    from sentence_transformers import SentenceTransformer, InputExample, losses
    from torch.utils.data import DataLoader

def get_paths(ratio):
    try:
        from google.colab import drive
        drive.mount('/content/drive', force_remount=True)
        data_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
        model_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/models'
    except ImportError:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../data'))
        model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../models'))
        
    return {
        'train_data': os.path.join(data_dir, f'train_final_ratio_1_{ratio}.csv'),
        'model_save': os.path.join(model_dir, f'bi_encoder-e5-ratio-1-{ratio}')
    }

def main():
    # --- BU DEĞERİ DEĞİŞTİREREK FARKLI ORANLARI EĞİTEBİLİRSİNİZ ---
    # 1 -> 1:1 Oranı (train_final_ratio_1_1.csv)
    # 2 -> 1:2 Oranı (train_final_ratio_1_2.csv)
    # 3 -> 1:3 Oranı (train_final_ratio_1_3.csv)
    RATIO = 3 
    # -------------------------------------------------------------
    
    paths = get_paths(RATIO)
    
    print(f"\nSeçilen Oran: 1:{RATIO}")
    print(f"Eğitim Veri seti yükleniyor: {paths['train_data']}")
    if not os.path.exists(paths['train_data']):
        print(f"Hata: {paths['train_data']} bulunamadı!")
        print("Lütfen önce mine_dynamic_negatives.py çalıştırdığınızdan emin olun.")
        sys.exit(1)
        
    train_df = pd.read_csv(paths['train_data'])
    print(f"Toplam Çift Sayısı: {len(train_df)}")
    
    print("Model inputları hazırlanıyor...")
    train_examples = []
    
    for _, row in train_df.iterrows():
        q_text = "query: " + str(row['query'])
        p_text = "passage: " + str(row['product_text'])
        label = float(row['label'])
        train_examples.append(InputExample(texts=[q_text, p_text], label=label))
        
    print(f"Hazırlanan örnek sayısı: {len(train_examples)}")
    
    batch_size = 128
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model_name = "intfloat/multilingual-e5-base"
    print(f"\nModel yükleniyor: {base_model_name} (Cihaz: {device})")
    model = SentenceTransformer(base_model_name, device=device)
    
    # OOM önlemek için maks dizi uzunluğunu 384 yapalım
    model.max_seq_length = 384
    
    print("CosineSimilarityLoss ayarlanıyor...")
    train_loss = losses.CosineSimilarityLoss(model=model)
    
    num_epochs = 1
    warmup_steps = int(len(train_dataloader) * num_epochs * 0.1)
    
    print("\n" + "="*50)
    print(f"🏆 E5 MODEL EĞİTİMİ BAŞLIYOR (ORAN 1:{RATIO})...")
    print("="*50)
    
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
        use_amp=True # A100 için FP16 Mixed Precision
    )
    
    print(f"\nEğitim tamamlandı! Model kaydediliyor: {paths['model_save']}")
    os.makedirs(os.path.dirname(paths['model_save']), exist_ok=True)
    model.save(paths['model_save'])
    print(f"Model başarıyla kaydedildi!")

if __name__ == '__main__':
    main()
