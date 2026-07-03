"""
Kaggle Trendyol 2026 - Adım X: Round 1 Model Eğitimi
Amaç: 'train_round1_with_negatives.csv' (Statik negatifli, soft-label) veri seti
üzerinde E5 modelini eğitmektir. Soft label (0.05) içerdiği için CosineSimilarityLoss kullanılır.
Bu model, Round 2'de (Dynamic Dense Hard Negative Mining) uzay hesaplamak 
ve PassageBM25 madenciliği için ana bileşen olacaktır.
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

def get_paths():
    try:
        from google.colab import drive
        print("Google Colab ortamı tespit edildi. Drive mount ediliyor...")
        drive.mount('/content/drive', force_remount=True)
        data_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/data'
        model_dir = '/content/drive/MyDrive/kaggle-trendyol-2026/models'
    except ImportError:
        print("Yerel (Local) çalışma ortamı tespit edildi.")
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../data'))
        model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../models'))
        
    return {
        'train_data': os.path.join(data_dir, 'train_round1_with_negatives.csv'),
        'model_save': os.path.join(model_dir, 'bi_encoder-e5-round1')
    }

def main():
    paths = get_paths()
    
    print("\nRound 1 Veri seti yükleniyor...")
    if not os.path.exists(paths['train_data']):
        print(f"Hata: {paths['train_data']} bulunamadı!")
        print("Lütfen önce mine_static_negatives.py scriptini çalıştırın.")
        sys.exit(1)
        
    train_df = pd.read_csv(paths['train_data'])
    print(f"Toplam Çift Sayısı: {len(train_df)}")
    
    print("Model inputları hazırlanıyor...")
    train_examples = []
    
    # CosineSimilarityLoss için: InputExample(texts=[query, passage], label=float_score)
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
    
    # OPTİMİZASYON: Maksimum dizi uzunluğunu sabitleyerek OOM'u önleyelim ve hızı artıralım.
    model.max_seq_length = 384
    
    # CosineSimilarityLoss, soft-labellara doğrudan uyumludur.
    print("CosineSimilarityLoss (Soft-Label Uyumu) ayarlanıyor...")
    train_loss = losses.CosineSimilarityLoss(model=model)
    
    num_epochs = 1
    warmup_steps = int(len(train_dataloader) * num_epochs * 0.1)
    
    print("\n" + "="*50)
    print("ROUND 1 MODEL EĞİTİMİ BAŞLIYOR...")
    print("="*50)
    
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
        use_amp=True  # A100 için FP16 (Mixed Precision) aktifleştirme
    )
    
    print(f"\nEğitim tamamlandı! Round 1 modeli kaydediliyor...")
    os.makedirs(os.path.dirname(paths['model_save']), exist_ok=True)
    model.save(paths['model_save'])
    print(f"Model şuraya başarıyla kaydedildi: {paths['model_save']}")

if __name__ == '__main__':
    main()
