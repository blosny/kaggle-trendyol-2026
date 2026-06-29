import sys
import os
import pandas as pd
import logging

# src klasörünü path'e ekleyelim ki modülleri import edebilelim
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../../')))

from src.data.preprocessing import DataPreprocessor
from src.features.negative_mining import NegativeMiner

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def main():
    # 1. Veriyi Yükle ve Ön İşleme Yap
    logging.info("--- ADIM 1: VERİ ÖN İŞLEME ---")
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))
    preprocessor = DataPreprocessor(data_dir=data_dir)
    preprocessor.load_data()
    
    # Hızlı test için veriyi kısıtlayabilirsiniz (örn: items = items.head(10000))
    # Şimdilik tüm veriyi işliyoruz
    preprocessor.preprocess_items()
    
    items_df = preprocessor.items
    terms_df = preprocessor.terms
    train_pairs_df = preprocessor.train
    
    # 2. Negatif Örnekleme (Hard & Easy)
    logging.info("--- ADIM 2: NEGATİF ÖRNEKLEME (NEGATIVE MINING) ---")
    miner = NegativeMiner(train_pairs=train_pairs_df, terms=terms_df, items=items_df)
    
    # BM25 modelini kur (962k ürün olduğu için RAM ve 1-2 dakika süre alabilir)
    miner.build_bm25()
    
    # Her pozitif eşleşme(query) için: 2 BM25 Hard Negative, 1 Rastgele Easy Negative üretelim.
    # Not: query'lerin sayısına göre toplam süre değişir.
    logging.info("Veri seti oluşturuluyor. Lütfen bekleyin...")
    final_train_df = miner.generate_negative_dataset(hard_neg_per_query=2, easy_neg_per_query=1)
    
    logging.info(f"Oluşturulan Final Veri Seti Boyutu: {len(final_train_df)} satır.")
    
    # Label dağılımına bakalım
    counts = final_train_df['label'].value_counts()
    logging.info(f"Label 1 (Pozitif): {counts.get(1, 0)}")
    logging.info(f"Label 0 (Negatif): {counts.get(0, 0)}")
    
    # 3. Diske Kaydet
    logging.info("--- ADIM 3: KAYIT ---")
    output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/train_with_negatives.csv'))
    final_train_df.to_csv(output_path, index=False)
    logging.info(f"Yeni veri seti başarıyla kaydedildi: {output_path}")

if __name__ == "__main__":
    main()
