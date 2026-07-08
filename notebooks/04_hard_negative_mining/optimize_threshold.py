"""
Kaggle Trendyol 2026 - Bi-Encoder Eşik (Threshold) Optimizasyon Scripti
Amaç: 'val_split.csv' kullanarak optimal F1 threshold değerini bulur.
Ardından bu optimal eşiği 'submission_raw_scores.csv' dosyasına uygulayarak 
hızlıca yeni bir submission dosyası üretir.
"""

import os
import sys
import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm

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
        'val_split': os.path.join(data_dir, 'processed', 'val_test_1_15_v2.csv'),
        'raw_scores': os.path.join(data_dir, 'submission_raw_scores.csv'),
        'model_path': os.path.join(model_dir, 'bi_encoder-e5-ratio-1-3'),
        'sub_out': os.path.join(data_dir, 'submission_e5_ratio_1_3_optimized.csv')
    }

def main():
    paths = get_paths()
    
    # 1. Ham Test Skorlarının Dağılımını Analiz Et
    print("Test setindeki ham benzerlik skorları analiz ediliyor...")
    if not os.path.exists(paths['raw_scores']):
        print(f"Hata: Ham skorlar bulunamadı ({paths['raw_scores']}). Lütfen önce infer_bi_encoder.py çalıştırın.")
        sys.exit(1)
        
    sub_df = pd.read_csv(paths['raw_scores'])
    print(f"Toplam Test Çifti: {len(sub_df)}")
    print("\n--- Test Benzerlik Skorları Dağılımı ---")
    print(sub_df['score'].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))
    
    # 2. Validation Seti Üzerinde Optimal Threshold Arama
    print(f"\nValidation seti yükleniyor: {paths['val_split']}")
    if not os.path.exists(paths['val_split']):
        print(f"Hata: {paths['val_split']} bulunamadı! Eşik değeri optimizasyonu için bu dosya gereklidir.")
        sys.exit(1)
        
    val_df = pd.read_csv(paths['val_split'])
    print(f"Validation Çift Sayısı: {len(val_df)}")
    
    print("Model yükleniyor...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(paths['model_path'], device=device)
    model.max_seq_length = 384
    
    print("Validation seti tahminleri hesaplanıyor...")
    val_inputs_q = ["query: " + str(q) for q in val_df['query']]
    val_inputs_p = ["passage: " + str(p) for p in val_df['product_text']]
    
    with torch.no_grad():
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu"):
            q_embs = model.encode(val_inputs_q, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
            p_embs = model.encode(val_inputs_p, batch_size=256, show_progress_bar=True, normalize_embeddings=True)
            
    # Cosine Similarity = Dot Product (L2 normalize edildikleri için)
    val_scores = np.sum(q_embs * p_embs, axis=1)
    y_true = val_df['label'].values
    
    print("\nFarklı Eşik Değerleri (Threshold) taranıyor...")
    best_f1 = 0.0
    best_thresh = 0.5
    
    # Geniş bir aralıkta tarayalım
    thresholds = np.arange(0.50, 0.96, 0.02)
    results = []
    
    for t in thresholds:
        y_pred = (val_scores > t).astype(int)
        f1 = f1_score(y_true, y_pred, average='macro')
        prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
        rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
        
        results.append({'Threshold': t, 'F1 (Macro)': f1, 'Precision': prec, 'Recall': rec})
        
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t
            
    results_df = pd.DataFrame(results)
    print("\n--- Doğrulama Sonuçları Tablosu ---")
    print(results_df.round(4).to_string(index=False))
    
    print("\n" + "="*50)
    print(f"🏆 EN İYİ THRESHOLD: {best_thresh:.3f}")
    print(f"🏆 EN İYİ MACRO F1   : {best_f1:.4f}")
    print("="*50)
    
    # 3. Bulunan Optimal Threshold'u Test Setine Uygula ve Kaydet
    print(f"\nTest setine optimal eşik uygulanıyor ({best_thresh:.3f})...")
    sub_df['prediction'] = (sub_df['score'] > best_thresh).astype(int)
    
    print(f"Optimize edilmiş submission dosyası kaydediliyor: {paths['sub_out']}")
    sub_df[['id', 'prediction']].to_csv(paths['sub_out'], index=False)
    
    print("\nTahmin Dağılımı Karşılaştırması:")
    print(sub_df['prediction'].value_counts())
    print("\nYENİ SUBMISSION DOSYASI HAZIR!")

if __name__ == '__main__':
    main()
