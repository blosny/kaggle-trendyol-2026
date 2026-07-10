import logging
import os
import sys

# Proje kökünü import path'e ekle
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.data.preprocessing import DataPreprocessor
from src.features.negative_mining import NegativeMiner
from src.paths import DATA_DIR, data_path, ensure_dirs

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def main() -> None:
    ensure_dirs()
    logging.info("Veri klasörü: %s", DATA_DIR)

    logging.info("--- ADIM 1: VERİ ÖN İŞLEME ---")
    preprocessor = DataPreprocessor()
    preprocessor.load_data()
    preprocessor.preprocess_items()

    items_df = preprocessor.items
    terms_df = preprocessor.terms
    train_pairs_df = preprocessor.train

    logging.info("--- ADIM 2: NEGATİF ÖRNEKLEME (NEGATIVE MINING) ---")
    miner = NegativeMiner(train_pairs=train_pairs_df, terms=terms_df, items=items_df)
    miner.build_bm25()

    logging.info("Veri seti oluşturuluyor. Lütfen bekleyin...")
    final_train_df = miner.generate_negative_dataset(hard_neg_per_query=4, easy_neg_per_query=2)

    logging.info("Oluşturulan final veri seti boyutu: %s satır", len(final_train_df))
    counts = final_train_df["label"].value_counts()
    logging.info("Label 1 (Pozitif): %s", counts.get(1, 0))
    logging.info("Label 0 (Negatif): %s", counts.get(0, 0))

    logging.info("--- ADIM 3: KAYIT ---")
    output_path = data_path("train_with_negatives.csv")
    final_train_df.to_csv(output_path, index=False)
    logging.info("Kaydedildi: %s", output_path)


if __name__ == "__main__":
    main()
