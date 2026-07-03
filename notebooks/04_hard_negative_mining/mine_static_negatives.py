"""
Kaggle Trendyol 2026 - Adım 4-6 (Round 1): Statik Negatif Madenciliği ve Denoising
[OPTİMİZE EDİLMİŞ SÜRÜM]

Amaç: Round 0 Bootstrap E5 modelini kullanarak statik negatifler üretir.
- Katman 1: Rastgele Kolay (Label: 0.0)
- Katman 2: Yapısal Zıtlık (Label: 0.05, Denoising'te Kategori Filtresi YOK, sadece E5)
- Katman 3: TF-IDF Hard (Label: 0.05, Denoising'te Kategori Filtresi VAR ve E5)
Üretilen veriler Round 1 eğitim seti olarak kaydedilir.

*A100 GPU OPTİMİZASYONU*: Pre-encoding ve TF-IDF Matris Çarpımı kullanır.

BU SÜRÜMDE YAPILAN OPTİMİZASYONLAR:
1) Embedding'ler artık 962k adet ayrı numpy array içeren bir dict yerine TEK BİR
   2D matris + item_id->satır_indeksi sözlüğü olarak tutuluyor. Oluşturma ve
   erişim maliyeti kökten azaldı (dict-of-arrays -> matrix+index).
2) Denoising adımında her negatif için ayrı ayrı np.dot çağırmak yerine, bir
   sorgunun tüm adayları TEK SEFERDE matris çarpımı (BLAS) ile skorlanıyor.
3) Ana madencileme döngüsü satır-bağımsız olduğu için fork tabanlı
   multiprocessing ile TÜM ÇEKİRDEKLERE dağıtılıyor (Linux/Colab'da COW bellek
   paylaşımı sayesinde miner nesnesi tekrar pickle'lanmadan paylaşılıyor).
   Fork kullanılamayan ortamlarda otomatik olarak seri moda düşer.
4) iterrows() -> itertuples(), tekrar tekrar hesaplanan "diğer kategoriler"
   listesi bir kez önceden hesaplanıyor, final DataFrame dict listesi yerine
   tuple listesinden inşa ediliyor.

NOT: Algoritmanın MANTIĞI (katman tanımları, eşikler, etiketler) birebir
korunmuştur; yalnızca uygulama/performans katmanı değiştirilmiştir.
"""

import os
import sys
import random
import logging
import subprocess
import multiprocessing as mp
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

try:
    import sentence_transformers
except ImportError:
    print("sentence-transformers kütüphanesi yükleniyor...")
    subprocess.run(["pip", "install", "-q", "sentence-transformers"], check=True)

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except ImportError:
    subprocess.run(["pip", "install", "-q", "scikit-learn"], check=True)
    from sklearn.feature_extraction.text import TfidfVectorizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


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
        'train_pos': os.path.join(data_dir, 'train_positives.csv'),
        'items': os.path.join(data_dir, 'items_preprocessed.csv'),
        'terms': os.path.join(data_dir, 'terms.csv'),
        'round0_model': os.path.join(model_dir, 'bi_encoder-e5-bootstrap-round0'),
        'round1_out': os.path.join(data_dir, 'train_round1_with_negatives.csv')
    }


class StaticNegativeMiner:
    def __init__(self, items_df, terms_df, positive_pairs_df):
        self.items_df = items_df

        self.query_dict = dict(zip(terms_df['term_id'], terms_df['query']))
        self.product_text_dict = dict(zip(items_df['item_id'], items_df['product_text']))
        self.gender_dict = dict(zip(items_df['item_id'], items_df['gender']))
        self.age_dict = dict(zip(items_df['item_id'], items_df['age_group']))
        self.category_dict = dict(zip(items_df['item_id'], items_df['category'].fillna('unknown')))

        self.top_category_dict = {}
        for iid, cat in self.category_dict.items():
            self.top_category_dict[iid] = cat.split('/')[0] if cat != 'unknown' else 'unknown'

        self.positive_pairs = defaultdict(set)
        for _, row in positive_pairs_df.iterrows():
            self.positive_pairs[row['term_id']].add(row['item_id'])

        logging.info("Yapısal gruplamalar hazırlanıyor...")
        self.items_by_gender = defaultdict(list)
        self.items_by_age = defaultdict(list)
        self.items_by_top_category = defaultdict(list)

        for row in items_df.itertuples(index=False):
            iid = row.item_id
            self.items_by_gender[row.gender].append(iid)
            self.items_by_age[row.age_group].append(iid)
            self.items_by_top_category[self.top_category_dict[iid]].append(iid)

        self.item_ids = list(items_df['item_id'].unique())

        # --- OPTİMİZASYON: Her çağrıda yeniden hesaplanan "diğer kategoriler"
        # listesini bir kez önceden hesapla (katman1_random içinde döngü başına
        # tekrar tekrar liste comprehension yapmayı önler) ---
        all_top_cats = [c for c in self.items_by_top_category.keys() if c != 'unknown']
        self.other_categories_map = {}
        for cat in self.items_by_top_category.keys():
            others = [c for c in all_top_cats if c != cat]
            self.other_categories_map[cat] = others if others else ['unknown']

        # --- TF-IDF İNDEKSİ (BM25'ten çok daha hızlı) ---
        logging.info("TF-IDF İndeksi oluşturuluyor...")
        self.corpus_texts = list(items_df['product_text'])
        self.corpus_ids = list(items_df['item_id'])

        self.vectorizer = TfidfVectorizer(lowercase=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.corpus_texts)

        logging.info("Tüm benzersiz sorgular için TF-IDF skorları önceden hesaplanıyor...")
        unique_term_ids = list(self.query_dict.keys())
        unique_q_texts = [self.query_dict[qid] for qid in unique_term_ids]

        q_matrix = self.vectorizer.transform(unique_q_texts)
        self.query_top_candidates = {}

        batch_size = 1000
        for i in tqdm(range(0, q_matrix.shape[0], batch_size), desc="TF-IDF Ön Hesaplama"):
            q_batch = q_matrix[i:i + batch_size]
            scores = q_batch.dot(self.tfidf_matrix.T).toarray()
            for j in range(scores.shape[0]):
                row_scores = scores[j]
                k = min(50, len(row_scores))
                top_indices = np.argpartition(row_scores, -k)[-k:]
                top_indices = top_indices[np.argsort(row_scores[top_indices])[::-1]]
                self.query_top_candidates[unique_term_ids[i + j]] = [
                    self.corpus_ids[idx] for idx in top_indices if row_scores[idx] > 0
                ]
        # ----------------------------------------

    def get_katman1_random(self, query_id, positive_iid, n=2):
        pos_top_cat = self.top_category_dict.get(positive_iid, 'unknown')
        positives = self.positive_pairs[query_id]
        other_categories = self.other_categories_map.get(pos_top_cat, ['unknown'])

        negatives = []
        while len(negatives) < n:
            cand_iid = random.choice(self.items_by_top_category[random.choice(other_categories)])
            if cand_iid not in positives and cand_iid not in negatives:
                negatives.append(cand_iid)
        return negatives

    def get_katman2_structural(self, query_id, positive_iid, n=2):
        pos_gender = self.gender_dict.get(positive_iid, 'unknown')
        pos_age = self.age_dict.get(positive_iid, 'unknown')
        pos_cat = self.category_dict.get(positive_iid, 'unknown')
        pos_top_cat = self.top_category_dict.get(positive_iid, 'unknown')

        positives = self.positive_pairs[query_id]
        negatives = []

        if pos_gender == 'erkek' and len(self.items_by_gender['kadın']) > 0:
            for _ in range(15):
                cand = random.choice(self.items_by_gender['kadın'])
                if cand not in positives and cand not in negatives:
                    negatives.append(cand); break
        elif pos_gender == 'kadın' and len(self.items_by_gender['erkek']) > 0:
            for _ in range(15):
                cand = random.choice(self.items_by_gender['erkek'])
                if cand not in positives and cand not in negatives:
                    negatives.append(cand); break

        if len(negatives) < n and pos_age == 'bebek' and len(self.items_by_age['yetişkin']) > 0:
            for _ in range(15):
                cand = random.choice(self.items_by_age['yetişkin'])
                if cand not in positives and cand not in negatives:
                    negatives.append(cand); break

        if len(negatives) < n and pos_top_cat != 'unknown':
            for _ in range(30):
                cand = random.choice(self.items_by_top_category[pos_top_cat])
                cand_cat = self.category_dict.get(cand, 'unknown')
                if cand_cat != pos_cat and cand not in positives and cand not in negatives:
                    negatives.append(cand)
                    if len(negatives) >= n:
                        break

        if len(negatives) < n:
            negatives.extend(self.get_katman1_random(query_id, positive_iid, n - len(negatives)))
        return negatives[:n]

    def get_katman3_hard(self, query_id, positives, n=10):
        cands = self.query_top_candidates.get(query_id, [])
        hard_candidates = []
        for cand_iid in cands:
            if cand_iid not in positives:
                hard_candidates.append(cand_iid)
                if len(hard_candidates) >= n:
                    break
        return hard_candidates

    def run_denoising(self, query_id, positive_iid, negative_iids, apply_structural_filter,
                       query_id_to_idx, item_id_to_idx, query_emb_matrix, item_emb_matrix):
        pos_gender = self.gender_dict.get(positive_iid, 'unknown')
        pos_age = self.age_dict.get(positive_iid, 'unknown')
        pos_cat = self.category_dict.get(positive_iid, 'unknown')

        filtered_iids = []
        for neg_iid in negative_iids:
            if apply_structural_filter:
                if (self.gender_dict.get(neg_iid, 'unknown') == pos_gender and
                        self.age_dict.get(neg_iid, 'unknown') == pos_age and
                        self.category_dict.get(neg_iid, 'unknown') == pos_cat and
                        pos_gender != 'unknown'):
                    continue  # Birebir yapısal eşleşme gizli pozitif kabul edilir
            filtered_iids.append(neg_iid)

        if query_emb_matrix is None or not filtered_iids:
            return filtered_iids

        q_idx = query_id_to_idx.get(query_id)
        if q_idx is None:
            return filtered_iids

        idx_list, kept_iids, passthrough = [], [], []
        for nid in filtered_iids:
            i = item_id_to_idx.get(nid)
            if i is None:
                passthrough.append(nid)
            else:
                idx_list.append(i)
                kept_iids.append(nid)

        clean_negatives = list(passthrough)
        if idx_list:
            # OPTİMİZASYON: n adet tekil np.dot çağrısı yerine TEK BİR
            # matris-vektör çarpımı (BLAS) ile toplu skorlama.
            scores = item_emb_matrix[idx_list] @ query_emb_matrix[q_idx]
            clean_negatives.extend(iid for iid, s in zip(kept_iids, scores) if s < 0.85)  # Güvenli negatif sınırı

        return clean_negatives


# ---------------------------------------------------------------------------
# Fork tabanlı multiprocessing için modül seviyesinde paylaşılan durum.
# fork() çağrıldığında bu değişkenler alt süreçlere COW (copy-on-write) ile
# aktarılır; tekrar pickle/serialize edilmeleri GEREKMEZ. Bu yüzden 962k'lık
# embedding matrisini ve miner nesnesini worker'lara "göndermeye" gerek yok.
# ---------------------------------------------------------------------------
_MINER = None
_QUERY_ID_TO_IDX = None
_ITEM_ID_TO_IDX = None
_QUERY_EMB_MATRIX = None
_ITEM_EMB_MATRIX = None


def _init_worker():
    """Her worker sürecinde random/np.random durumunu bağımsızlaştırır.
    (fork sonrası tüm süreçler aynı RNG state'ini miras alır; bu da
    süreçler arasında korelasyonlu rastgelelik üretir. PID + urandom ile
    her worker'ı ayrı ayrı yeniden tohumluyoruz.)"""
    seed = os.getpid() ^ int.from_bytes(os.urandom(4), 'little')
    random.seed(seed)
    np.random.seed(seed % (2 ** 31 - 1))


def _mine_row(args):
    qid, iid = args
    miner = _MINER
    q_text = miner.query_dict[qid]

    k1_negs = miner.get_katman1_random(qid, iid, n=2)

    k2_negs = miner.get_katman2_structural(qid, iid, n=3)
    k2_clean = miner.run_denoising(
        qid, iid, k2_negs, apply_structural_filter=False,
        query_id_to_idx=_QUERY_ID_TO_IDX, item_id_to_idx=_ITEM_ID_TO_IDX,
        query_emb_matrix=_QUERY_EMB_MATRIX, item_emb_matrix=_ITEM_EMB_MATRIX
    )

    k3_negs = miner.get_katman3_hard(qid, miner.positive_pairs[qid], n=8)
    k3_clean = miner.run_denoising(
        qid, iid, k3_negs, apply_structural_filter=True,
        query_id_to_idx=_QUERY_ID_TO_IDX, item_id_to_idx=_ITEM_ID_TO_IDX,
        query_emb_matrix=_QUERY_EMB_MATRIX, item_emb_matrix=_ITEM_EMB_MATRIX
    )

    rows = []
    for neg in k1_negs[:1]:
        rows.append((qid, neg, q_text, miner.product_text_dict[neg], 0.0, 'k1_random'))
    for neg in k2_clean[:2]:
        rows.append((qid, neg, q_text, miner.product_text_dict[neg], 0.05, 'k2_structural'))
    for neg in k3_clean[:3]:
        rows.append((qid, neg, q_text, miner.product_text_dict[neg], 0.05, 'k3_tfidf_hard'))
    return rows


def main():
    global _MINER, _QUERY_ID_TO_IDX, _ITEM_ID_TO_IDX, _QUERY_EMB_MATRIX, _ITEM_EMB_MATRIX

    paths = get_paths()
    print("Preprocessed veriler yükleniyor...")
    items_df = pd.read_csv(paths['items'])
    terms_df = pd.read_csv(paths['terms'])
    train_pos = pd.read_csv(paths['train_pos'])

    query_emb_matrix = None
    item_emb_matrix = None
    query_id_to_idx = {}
    item_id_to_idx = {}

    try:
        from sentence_transformers import SentenceTransformer
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and os.path.exists(paths['round0_model']):
            print(f"Round 0 Bootstrap Modeli Yükleniyor: {paths['round0_model']}")
            bootstrap_model = SentenceTransformer(paths['round0_model'], device=device)

            print("\n[A100 GPU AKTİF] Tüm Sorgular Pre-encoding ile Vektörize Ediliyor...")
            unique_term_ids = train_pos['term_id'].unique()
            query_dict_local = dict(zip(terms_df['term_id'], terms_df['query']))
            q_texts = ["query: " + str(query_dict_local[qid]) for qid in unique_term_ids]

            # OPTİMİZASYON: Sonuç doğrudan tek bir 2D matris olarak tutulur;
            # 962k/terim adet ayrı numpy array içeren dict oluşturma maliyeti
            # ortadan kalkar.
            query_emb_matrix = bootstrap_model.encode(
                q_texts, batch_size=256, show_progress_bar=True, normalize_embeddings=True
            ).astype('float32', copy=False)
            query_id_to_idx = {qid: i for i, qid in enumerate(unique_term_ids)}

            print("\n[A100 GPU AKTİF] Tüm Ürünler (962k) Pre-encoding ile Vektörize Ediliyor (Büyük Veri)...")
            p_texts = ["passage: " + str(p) for p in items_df['product_text']]
            item_emb_matrix = bootstrap_model.encode(
                p_texts, batch_size=1024, show_progress_bar=True, normalize_embeddings=True
            ).astype('float32', copy=False)
            item_id_to_idx = {iid: i for i, iid in enumerate(items_df['item_id'])}

            del bootstrap_model
            torch.cuda.empty_cache()
            print("Pre-encoding tamamlandı! GPU belleği temizlendi.\n")

        else:
            print("Uyarı: CUDA yok veya Round 0 modeli bulunamadı. Denoising vektörel filtresi atlanıyor.")
    except Exception as e:
        print(f"Model yükleme hatası: {e}")

    miner = StaticNegativeMiner(items_df, terms_df, train_pos)

    print("\n[TRAIN] Round 1 Statik Negatif Madenciliği Başlıyor...")

    columns = ['term_id', 'item_id', 'query', 'product_text', 'label', 'type']

    # OPTİMİZASYON: iterrows() -> itertuples() (çok daha hızlı satır erişimi)
    positive_rows = [
        (row.term_id, row.item_id, miner.query_dict[row.term_id],
         miner.product_text_dict[row.item_id], 1.0, 'positive')
        for row in train_pos.itertuples(index=False)
    ]

    pairs = list(zip(train_pos['term_id'].tolist(), train_pos['item_id'].tolist()))

    # Worker süreçlerinin fork ile paylaşacağı modül-seviyesi durumu ayarla
    _MINER = miner
    _QUERY_ID_TO_IDX = query_id_to_idx
    _ITEM_ID_TO_IDX = item_id_to_idx
    _QUERY_EMB_MATRIX = query_emb_matrix
    _ITEM_EMB_MATRIX = item_emb_matrix

    n_jobs = max(1, (os.cpu_count() or 2) - 1)
    negative_rows = []

    used_parallel = False
    if os.name == 'posix' and n_jobs > 1:
        try:
            ctx = mp.get_context('fork')
            with ctx.Pool(processes=n_jobs, initializer=_init_worker) as pool:
                for result in tqdm(
                    pool.imap(_mine_row, pairs, chunksize=500),
                    total=len(pairs),
                    desc=f"Statik Negatifler Üretiliyor ({n_jobs} çekirdek, Paralel)"
                ):
                    negative_rows.extend(result)
            used_parallel = True
        except Exception as e:
            logging.warning(f"Paralel işleme başarısız oldu, seri moda düşülüyor: {e}")
            negative_rows = []

    if not used_parallel:
        _init_worker()
        for pair in tqdm(pairs, desc="Statik Negatifler Üretiliyor (Seri)"):
            negative_rows.extend(_mine_row(pair))

    all_rows = positive_rows + negative_rows
    final_df = pd.DataFrame(all_rows, columns=columns)
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\nDosya kaydediliyor: {paths['round1_out']}")
    final_df.to_csv(paths['round1_out'], index=False)
    print(f"Toplam Satır: {len(final_df)} | Pozitif: {len(final_df[final_df['label']==1.0])} | "
          f"Negatif: {len(final_df[final_df['label']<1.0])}")


if __name__ == '__main__':
    main()
