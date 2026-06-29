import pandas as pd
import matplotlib.pyplot as plt
import seaborn as plt_sns
import os
import argparse

# Setup output directory
OUTPUT_DIR = r"C:\Users\flower\.gemini\antigravity-ide\brain\7d2a811a-556a-46d5-8abf-8991437668b2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Seaborn style
plt_sns.set_theme(style="whitegrid")

print("Yükleniyor: terms.csv...")
terms = pd.read_csv('data/terms.csv')
print("Yükleniyor: items.csv...")
items = pd.read_csv('data/items.csv')

# 1. Query kelime uzunlukları
print("Sorgu (query) uzunlukları analiz ediliyor...")
terms['word_count'] = terms['query'].astype(str).apply(lambda x: len(x.split()))
plt.figure(figsize=(10, 5))
plt_sns.countplot(data=terms[terms['word_count'] <= 15], x='word_count', palette='viridis')
plt.title("Arama Terimleri (Query) Kelime Sayısı Dağılımı")
plt.xlabel("Kelime Sayısı")
plt.ylabel("Frekans")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'query_length_dist.png'))
plt.close()

# 2. Ürün Cinsiyet (gender) Dağılımı
print("Cinsiyet (gender) dağılımı analiz ediliyor...")
plt.figure(figsize=(8, 5))
items['gender'].value_counts().plot(kind='pie', autopct='%1.1f%%', colors=plt_sns.color_palette('pastel'))
plt.title("Ürün Cinsiyet (Gender) Dağılımı")
plt.ylabel("")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'gender_dist.png'))
plt.close()

# 3. Yaş Grubu (age_group) Dağılımı
print("Yaş grubu (age_group) dağılımı analiz ediliyor...")
plt.figure(figsize=(8, 5))
items['age_group'].value_counts().plot(kind='bar', color='skyblue')
plt.title("Ürün Yaş Grubu (Age Group) Dağılımı")
plt.xlabel("Yaş Grubu")
plt.ylabel("Ürün Sayısı")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'age_group_dist.png'))
plt.close()

# 4. En çok ürün bulunan 10 Kategori
print("Kategori dağılımı analiz ediliyor...")
plt.figure(figsize=(12, 6))
top_categories = items['category'].value_counts().head(10)
plt_sns.barplot(y=top_categories.index, x=top_categories.values, palette='mako')
plt.title("En Çok Ürün Bulunan 10 Kategori")
plt.xlabel("Ürün Sayısı")
plt.ylabel("Kategori")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'top_categories.png'))
plt.close()

print("Analizler tamamlandı ve grafikler kaydedildi.")
