"""
Kaggle Trendyol 2026 - Adım 3 (Round 0): E5 Bootstrap Model Eğitimi
Amaç: Sadece 250k orijinal pozitif çiftleri kullanarak, 'In-Batch Negatives' 
(contrastive learning) yöntemiyle E5 modelini ısıtmaktır. Bu model hiçbir 
sentetik negatif görmediği için döngüsellik (circular dependency) riski taşımaz.
Sadece Round 1 (Denoising) ve Round 2 (Dense Mining) için embedding uzayı sağlayacaktır.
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
        'train_pos': os.path.join(data_dir, 'train_positives.csv'),
        'items': os.path.join(data_dir, 'items_preprocessed.csv'),
        'terms': os.path.join(data_dir, 'terms.csv'),
        'model_save': os.path.join(model_dir, 'bi_encoder-e5-bootstrap-round0')
    }

def main():
    paths = get_paths()
    
    print("\nVeri setleri yükleniyor...")
    if not os.path.exists(paths['train_pos']) or not os.path.exists(paths['items']):
        print("Hata: train_positives.csv veya items_preprocessed.csv bulunamadı!")
        print("Lütfen önce Adım 0 ve Adım 1 scriptlerini çalıştırdığınızdan emin olun.")
        sys.exit(1)
        
    train_pos_df = pd.read_csv(paths['train_pos'])
    items_df = pd.read_csv(paths['items'])
    terms_df = pd.read_csv(paths['terms'])
    
    # Hızlı erişim için dictionary
    query_dict = dict(zip(terms_df['term_id'], terms_df['query']))
    product_dict = dict(zip(items_df['item_id'], items_df['product_text']))
    
    print(f"Toplam Pozitif Eğitim Çifti: {len(train_pos_df)}")
    
    # E5 Formatında InputExample oluşturulması (SADECE POZİTİFLER)
    print("Model inputları hazırlanıyor...")
    train_examples = []
    
    # Döngüsellik riskini ortadan kaldırmak için sadece pozitifleri (Anchor, Positive) 
    # olarak veriyoruz. Negatif üretimi loss fonksiyonunun içinde in-batch olarak yapılacak.
    for _, row in train_pos_df.iterrows():
        q_text = "query: " + str(query_dict.get(row['term_id'], ""))
        p_text = "passage: " + str(product_dict.get(row['item_id'], ""))
        train_examples.append(InputExample(texts=[q_text, p_text]))
        
    print(f"Hazırlanan örnek sayısı: {len(train_examples)}")
    
    # DataLoader
    # Batch size kritik: In-batch negatives için batch size ne kadar büyükse,
    # bir örnek için üretilen negatif o kadar çeşitli olur. (T4 GPU için 32-64 ideal)
    batch_size = 64 
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    
    # Model Yükleme
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_model_name = "intfloat/multilingual-e5-base"
    print(f"\nModel yükleniyor: {base_model_name} (Cihaz: {device})")
    model = SentenceTransformer(base_model_name, device=device)
    
    # In-Batch Negatives kullanan kayıp fonksiyonu (MultipleNegativesRankingLoss)
    print("MultipleNegativesRankingLoss (In-Batch Negatives) ayarlanıyor...")
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    
    # Eğitim parametreleri
    num_epochs = 1
    warmup_steps = int(len(train_dataloader) * num_epochs * 0.1)
    
    print("\n" + "="*50)
    print("ROUND 0 BOOTSTRAP EĞİTİMİ BAŞLIYOR...")
    print("="*50)
    
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        show_progress_bar=True
    )
    
    # Modelin kaydedilmesi
    print(f"\nEğitim tamamlandı! Round 0 Bootstrap modeli kaydediliyor...")
    os.makedirs(os.path.dirname(paths['model_save']), exist_ok=True)
    model.save(paths['model_save'])
    print(f"Model şuraya başarıyla kaydedildi: {paths['model_save']}")

if __name__ == '__main__':
    main()
