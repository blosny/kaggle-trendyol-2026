    """
    Kaggle Trendyol 2026 - Cross-Encoder Değerlendirme ve Eşik Optimizasyonu
    Amaç: Eğitilen Cross-Encoder modelini 'val_split.csv' üzerinde test ederek 
    en iyi F1 skorunu veren eşik değerini (threshold) bulur.
    """

    import os
    import sys
    import pandas as pd
    import numpy as np
    import torch
    from sentence_transformers.cross_encoder import CrossEncoder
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
            'val_split': os.path.join(data_dir, 'val_split.csv'),
            'model_path': os.path.join(model_dir, 'cross-encoder-e5-ratio-1-3')
        }

    def main():
        paths = get_paths()
        
        print(f"Validation seti yükleniyor: {paths['val_split']}")
        if not os.path.exists(paths['val_split']):
            print(f"Hata: {paths['val_split']} bulunamadı!")
            sys.exit(1)
            
        val_df = pd.read_csv(paths['val_split'])
        print(f"Validation Orijinal Çift Sayısı: {len(val_df)}")
        
        # KDD Cup 2022 (Amazon) Optimizasyonu:
        # Test setinin dengesizliğini taklit etmek için validation'ı 1:15 (1 pozitif / 15 negatif) oranında örnekleyelim
        val_pos = val_df[val_df['label'] == 1.0]
        val_neg = val_df[val_df['label'] == 0.0]
        
        # Negatifleri koruyup, pozitifleri 1:15 oranına denk gelecek şekilde örnekleyelim
        target_pos_count = int(len(val_neg) / 15)
        if len(val_pos) > target_pos_count:
            val_pos = val_pos.sample(n=target_pos_count, random_state=42)
            
        val_df = pd.concat([val_pos, val_neg]).sample(frac=1, random_state=42).reset_index(drop=True)
        print(f"Test Dağılım Simülasyonu Sonrası Validation Çift Sayısı: {len(val_df)}")
        print(f"Simülasyon Dağılımı: Pozitif: {len(val_pos)} (%{(len(val_pos)/len(val_df)*100):.2f}) | Negatif: {len(val_neg)}")
        
        print("Cross-Encoder Modeli yükleniyor...")
        # OPTİMİZASYON: Google Drive FUSE önbelleğini yenilenmeye zorlayarak senkronizasyon hatasını önleyelim
        parent_dir = os.path.dirname(paths['model_path'])
        if os.path.exists(parent_dir):
            try:
                os.listdir(parent_dir)
            except Exception:
                pass
                
        if not os.path.exists(paths['model_path']):
            print(f"Hata: Model bulunamadı: {paths['model_path']}")
            parent_dir = os.path.dirname(paths['model_path'])
            if os.path.exists(parent_dir):
                print(f"Mevcut Modeller Klasöründeki Dosyalar/Klasörler: {os.listdir(parent_dir)}")
            else:
                print(f"Modeller Klasörü (parent) bile bulunamadı: {parent_dir}")
            sys.exit(1)
            
        # Cross-Encoder modelini yükle
        model = CrossEncoder(paths['model_path'], max_length=192, device="cuda" if torch.cuda.is_available() else "cpu")
        
        print("Tahminler hesaplanıyor (Bu işlem T4'te birkaç dakika, A100'de saniyeler sürer)...")
        inputs = [[str(row['query']), str(row['product_text'])] for _, row in val_df.iterrows()]
        
        # Batch predict
        with torch.no_grad():
            scores = model.predict(inputs, batch_size=256, show_progress_bar=True)
            
        y_true = val_df['label'].values
        
        print("\nFarklı Eşik Değerleri (Threshold) taranıyor...")
        best_f1 = 0.0
        best_thresh = 0.5
        
        # Dengesiz veri setinde optimal eşik değeri çok daha yüksek çıkacaktır (0.10 ile 0.90 arasını tarayalım)
        thresholds = np.arange(0.10, 0.90, 0.05)
        results = []
        
        for t in thresholds:
            y_pred = (scores > t).astype(int)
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
        print(f"🏆 EN İYİ THRESHOLD: {best_thresh:.2f}")
        print(f"🏆 EN İYİ MACRO F1   : {best_f1:.4f}")
        print("="*50)

    if __name__ == '__main__':
        main()
