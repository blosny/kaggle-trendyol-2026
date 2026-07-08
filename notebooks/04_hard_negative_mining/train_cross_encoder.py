"""
Kaggle Trendyol 2026 - Cross-Encoder Model Eğitimi (train_v3_perfect)
Amaç: dbmdz/bert-base-turkish-cased ile Cross-Encoder eğitir.
T4 (16GB): batch_size=16, max_length=128 | A100: daha büyük batch otomatik seçilir.
"""

import gc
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
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(script_dir, "../.."))
    sys.path.insert(0, os.path.join(repo_root, "scripts"))
    from colab_paths import get_data_dir, get_model_dir

    data_dir = get_data_dir(__file__)
    model_dir = get_model_dir(__file__)

    return {
        "train_data": os.path.join(data_dir, "processed", "train_v3_perfect.csv"),
        "model_save": os.path.join(model_dir, "cross-encoder-v3"),
    }


def pick_train_config() -> tuple[int, int, bool]:
    """(batch_size, max_length, use_amp) — GPU belleğine göre."""
    if os.environ.get("TRAIN_BATCH_SIZE"):
        bs = int(os.environ["TRAIN_BATCH_SIZE"])
        ml = int(os.environ.get("TRAIN_MAX_LENGTH", "128"))
        return bs, ml, torch.cuda.is_available()

    if not torch.cuda.is_available():
        return 8, 128, False

    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    name = torch.cuda.get_device_name(0)
    print(f"GPU: {name} ({total_gb:.1f} GB)")

    if total_gb >= 35:
        return 128, 192, True
    if total_gb >= 20:
        return 64, 160, True
    # T4 / L4 / 16GB
    return 16, 128, True


def main():
    paths = get_paths()

    print("Eğitim verisi yükleniyor...")
    if not os.path.exists(paths["train_data"]):
        print(f"Hata: {paths['train_data']} bulunamadı!")
        sys.exit(1)

    train_df = pd.read_csv(paths["train_data"])
    print(f"Toplam Veri Sayısı: {len(train_df)}")

    print("InputExample'lar oluşturuluyor...")
    train_samples = [
        InputExample(
            texts=[str(row["query"]), str(row["product_text"])],
            label=float(row["label"]),
        )
        for _, row in train_df.iterrows()
    ]
    print(f"Hazırlanan örnek sayısı: {len(train_samples)}")

    batch_size, max_length, use_amp = pick_train_config()
    print(f"Eğitim ayarları: batch_size={batch_size}, max_length={max_length}, amp={use_amp}")

    train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=batch_size)

    base_model = "dbmdz/bert-base-turkish-cased"
    print(f"Model yükleniyor ({base_model})...")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    model = CrossEncoder(base_model, num_labels=1, max_length=max_length, device=device)

    num_epochs = int(os.environ.get("TRAIN_EPOCHS", "1"))
    warmup_steps = int(len(train_dataloader) * num_epochs * 0.1)

    print("\n" + "=" * 50)
    print("CROSS-ENCODER MODEL EĞİTİMİ BAŞLIYOR...")
    print("=" * 50)

    model.fit(
        train_dataloader=train_dataloader,
        epochs=num_epochs,
        warmup_steps=warmup_steps,
        output_path=paths["model_save"],
        show_progress_bar=True,
        use_amp=use_amp,
        gradient_accumulation_steps=int(os.environ.get("GRAD_ACCUM", "1")),
    )

    print("Model kaydediliyor...")
    model.save(paths["model_save"])
    print(f"\nModel başarıyla eğitildi: {paths['model_save']}")


if __name__ == "__main__":
    main()
