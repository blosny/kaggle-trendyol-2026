"""
Colab Validation Split Script
Amaç: Modellerimizi eğitirken ve denerken Kaggle'a göndermeden lokal F1 skorumuzu 
ölçebilmek için eğitim verisini %80 Train ve %20 Validation olarak ayırıyoruz.
"""
import subprocess
subprocess.run(["pip", "install", "-q", "pandas", "scikit-learn"], check=True)

from google.colab import drive
import os
import pandas as pd
from sklearn.model_selection import train_test_split

drive.mount('/content/drive', force_remount=True)

DATA_PATH = '/content/drive/MyDrive/kaggle-trendyol-2026/data/train_with_negatives.csv'
TRAIN_OUT = '/content/drive/MyDrive/kaggle-trendyol-2026/data/train_split.csv'
VAL_OUT = '/content/drive/MyDrive/kaggle-trendyol-2026/data/val_split.csv'

print(f"Veri yükleniyor: {DATA_PATH}")
df = pd.read_csv(DATA_PATH)
print(f"Toplam Veri Sayısı: {len(df)}")

print("Veri %80 Eğitim, %20 Doğrulama (Validation) olarak bölünüyor...")
# Label dağılımının bozulmaması için (örneğin %50 pozitif, %50 negatif) stratify kullanıyoruz.
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])

print(f"Bölünme tamamlandı!")
print(f"Eğitim Seti (Train): {len(train_df)} satır")
print(f"Doğrulama Seti (Validation): {len(val_df)} satır")

print("Google Drive'a kaydediliyor...")
train_df.to_csv(TRAIN_OUT, index=False)
val_df.to_csv(VAL_OUT, index=False)

drive.flush_and_unmount()
print("Kayıt tamamlandı! 'train_split.csv' ve 'val_split.csv' artık hazır.")
