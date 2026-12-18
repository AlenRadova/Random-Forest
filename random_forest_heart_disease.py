"""
RANDOM FOREST - KLASIFIKASI PENYAKIT JANTUNG
Dataset : heart_statlog_cleveland_hungary_lengkap.csv (1190 baris, 11 fitur + target)
Target  : target -> 1 = penyakit jantung, 0 = normal

Cara kerja Random Forest (ringkas):
  Banyak pohon keputusan dilatih dari sampel data acak (bootstrap) dan fitur acak.
  Saat memprediksi, tiap pohon memberi suara dan kelas terbanyak menjadi hasil akhir.

Alur: 1 Eksplorasi -> 2 Pembersihan -> 3 Split -> 4 Latih -> 5 Evaluasi
      -> 6 Fitur terpenting -> 7 Prediksi pasien baru

Cara pakai: python random_forest_heart_disease.py
(file CSV harus berada di folder yang sama)
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")                      # simpan grafik ke file, tanpa jendela
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

DATA_PATH = "heart_statlog_cleveland_hungary_lengkap.csv"
OUT_DIR = "hasil_random_forest"
RANDOM_STATE = 42      # mengunci pengacakan agar hasil selalu sama
TEST_SIZE = 0.2        # 20% data untuk uji, 80% untuk latih
os.makedirs(OUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")

# ----------------------------------------------------------------------------
# 1. EKSPLORASI DATA
# Ringkasan: mengenali data lebih dulu, yaitu ukuran, data kosong, duplikat,
# nilai tidak wajar, dan sebaran kelas target.
# ----------------------------------------------------------------------------
print("\n[1] EKSPLORASI DATA")
df = pd.read_csv(DATA_PATH)
print("Ukuran data       :", df.shape)
print("Missing value     :", int(df.isna().sum().sum()))
print("Baris duplikat    :", int(df.duplicated().sum()))
print("Kolesterol = 0    :", int((df["cholesterol"] == 0).sum()))
print("Tekanan darah = 0 :", int((df["resting bp s"] == 0).sum()))
print(df["target"].value_counts().rename({0: "Normal", 1: "Penyakit jantung"}))



# ----------------------------------------------------------------------------
# 2. PEMBERSIHAN DATA
# Ringkasan: baris kembar dibuang agar tidak ada data yang sama di data latih
# dan data uji. Kolesterol 0 dan tekanan darah 0 mustahil secara medis, jadi
# dianggap data hilang (NaN) lalu diisi median.
# ----------------------------------------------------------------------------
print("\n[2] PEMBERSIHAN DATA")
# Catat kondisi data SEBELUM diproses (untuk tabel perbandingan di akhir bagian ini)
awal = {"Jumlah baris": len(df),
        "Baris duplikat": int(df.duplicated().sum()),
        "Kolesterol = 0": int((df["cholesterol"] == 0).sum()),
        "Tekanan darah = 0": int((df["resting bp s"] == 0).sum()),
        "Nilai kosong (NaN)": int(df.isna().sum().sum())}
n0 = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"Duplikat dibuang: {n0} -> {len(df)} baris")

df["cholesterol"] = df["cholesterol"].replace(0, np.nan)
df["resting bp s"] = df["resting bp s"].replace(0, np.nan)
print(f"Nilai 0 diisi median -> kolesterol: {int(df['cholesterol'].isna().sum())}"
      f" | tekanan darah: {int(df['resting bp s'].isna().sum())}")
print(f"Nilai median pengisi  -> kolesterol: {df['cholesterol'].median():.0f} mg/dl"
      f" | tekanan darah: {df['resting bp s'].median():.0f} mm Hg")

# Simpan dataset yang telah diproses (nilai kosong diisi median)
df_proses = df.copy()
for kolom in ["cholesterol", "resting bp s"]:
    df_proses[kolom] = df_proses[kolom].fillna(df_proses[kolom].median())
df_proses.to_csv(f"{OUT_DIR}/dataset_terproses.csv", index=False)

# Tabel perbandingan sebelum dan sesudah preprocessing
akhir = {"Jumlah baris": len(df_proses),
         "Baris duplikat": int(df_proses.duplicated().sum()),
         "Kolesterol = 0": int((df_proses["cholesterol"] == 0).sum()),
         "Tekanan darah = 0": int((df_proses["resting bp s"] == 0).sum()),
         "Nilai kosong (NaN)": int(df_proses.isna().sum().sum())}
print("\nRINGKASAN SEBELUM DAN SESUDAH PREPROCESSING")
print(f"{'':<22}{'Sebelum':>10}{'Sesudah':>10}")
for k in awal:
    print(f"{k:<22}{awal[k]:>10}{akhir[k]:>10}")

FITUR = [c for c in df.columns if c != "target"] # mengambil seluruh nama kolom dataset kecuali kolom target
X = df[FITUR]          # mengambil seluruh kolom fitur sebagai data latih
y = df["target"]       # mengambil kolom target sebagai label kelas

# ----------------------------------------------------------------------------
# 3. SPLIT DATA LATIH DAN UJI
# Ringkasan: 80% data untuk melatih model, 20% disimpan untuk menguji.
# stratify=y menjaga proporsi kelas 0/1 sama di kedua bagian.
# ----------------------------------------------------------------------------
print("\n[3] SPLIT DATA")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE) # random_state mengunci pengacakan agar hasil selalu sama
print(f"Data latih: {len(X_train)} | Data uji: {len(X_test)}") # stratify menjaga proporsi kelas target tetap sama di data latih dan uji

# ----------------------------------------------------------------------------
# 4. LATIH RANDOM FOREST
# Ringkasan: Pipeline = (1) isi data kosong dengan median, (2) Random Forest.
# Median dihitung hanya dari data latih agar data uji tidak "bocor" ke proses
# latih. Akurasi OOB adalah akurasi dari data yang tidak terambil saat
# bootstrap, jadi bisa dipakai sebagai uji tambahan tanpa data khusus.
# ----------------------------------------------------------------------------
print("\n[4] LATIH RANDOM FOREST")
model = Pipeline([ # pipline digunakan untuk menggabungkan beberapa proses menjadi satu alur kerja. mengisi data kosong dengan median dan melatih model random forest
    ("imputer", SimpleImputer(strategy="median")), # simpleimputer digunakan untuk mengisi nilai yang kosong dengan strategi median
    ("model", RandomForestClassifier(
        n_estimators=200,        # model membuat 200 pohon keputusan
        max_features="sqrt",     # tiap split hanya melihat sebagian fitur acak
        bootstrap=True,          # tiap pohon dilatih dari sampel acak dari data latih
        oob_score=True,          # OOB digunakan untuk memperkirakan kemampuan model menggunakan data latih yang tidak dipakai oleh masing-masing pohon saat proses bootstrap.
        random_state=RANDOM_STATE,
        n_jobs=-1)),             # pakai semua core CPU
])
model.fit(X_train, y_train) # melatih model random forest dengan data latih
rf = model.named_steps["model"] # digunakan untuk mengambil salah satu proses berdasarkan namanya.
print(f"Akurasi OOB (data latih): {rf.oob_score_:.2%}")

# ----------------------------------------------------------------------------
# 5. EVALUASI PADA DATA UJI
# Ringkasan: model menebak data uji yang belum pernah dilihat, lalu tebakan
# dibandingkan dengan jawaban sebenarnya.
#   Accuracy  = persen tebakan yang benar
#   Precision = dari yang ditebak sakit, berapa persen yang benar sakit
#   Recall    = dari yang benar-benar sakit, berapa persen yang terdeteksi
#   F1-score  = keseimbangan precision dan recall
# ----------------------------------------------------------------------------
print("\n[5] EVALUASI PADA DATA UJI")
y_pred = model.predict(X_test)
hasil = {
    "Accuracy (%)": accuracy_score(y_test, y_pred) * 100, # Accuracy mengukur berapa banyak prediksi yang benar dibandingkan seluruh prediksi.
    "Precision (%)": precision_score(y_test, y_pred) * 100, # Precision mengukur seberapa tepat model ketika memprediksi pasien memiliki penyakit jantung.
    "Recall (%)": recall_score(y_test, y_pred) * 100, # Recall mengukur seberapa banyak pasien yang benar-benar sakit berhasil ditemukan oleh model.
    "F1-score (%)": f1_score(y_test, y_pred) * 100, # F1-Score merupakan gabungan antara Precision dan Recall.
}
for nama, nilai in hasil.items():
    print(f"{nama:<14}: {nilai:.2f}%")
print("\nConfusion matrix (baris = kenyataan, kolom = tebakan):")
print(confusion_matrix(y_test, y_pred))
pd.DataFrame([hasil]).round(2).to_csv(f"{OUT_DIR}/ringkasan_model.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Normal", "Jantung"], cmap="Blues", ax=ax)
ax.set_title("Confusion Matrix (data uji)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_evaluasi.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 6. FITUR TERPENTING
# Ringkasan: feature importance menunjukkan seberapa besar tiap fitur
# menurunkan Gini (ketidakmurnian) di seluruh pohon. Makin besar, makin
# berpengaruh terhadap hasil prediksi.
# ----------------------------------------------------------------------------
print("\n[6] FITUR TERPENTING")
importance = pd.Series(rf.feature_importances_ * 100, index=FITUR
                       ).sort_values(ascending=False) # di urutkan dari yang terbesar ke terkecil
print(importance.round(2).astype(str).add("%").to_string())
importance.round(2).rename("importance (%)").to_csv(
    f"{OUT_DIR}/feature_importance.csv")

plt.figure(figsize=(8, 5))
importance.sort_values().plot(kind="barh", color="#2E86AB")
plt.xlabel("Importance (%)")
plt.title("Feature Importance Random Forest")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_feature_importance.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 7. PREDIKSI PASIEN BARU (MAJORITY VOTING)
# Ringkasan: data satu pasien diberikan ke setiap pohon. Tiap pohon memilih
# 0 atau 1, lalu kelas dengan suara terbanyak menjadi hasil akhir.
# ----------------------------------------------------------------------------
print("\n[7] PREDIKSI PASIEN BARU")
pasien = pd.DataFrame([{
    "age": 55, "sex": 1, "chest pain type": 4, "resting bp s": 140,
    "cholesterol": 240, "fasting blood sugar": 0, "resting ecg": 0,
    "max heart rate": 120, "exercise angina": 1, "oldpeak": 1.5,
    "ST slope": 2,
}])
data_pasien = model.named_steps["imputer"].transform(pasien)
suara = np.array([int(pohon.predict(data_pasien)[0]) for pohon in rf.estimators_])
n_sakit, n_normal = int((suara == 1).sum()), int((suara == 0).sum())
print(f"Suara 'Penyakit jantung': {n_sakit} dari {len(suara)} pohon")
print(f"Suara 'Normal'          : {n_normal} dari {len(suara)} pohon")
print("Hasil majority voting   :",
      "PENYAKIT JANTUNG" if n_sakit > n_normal else "NORMAL")

print(f"\nSemua hasil tersimpan di folder: {OUT_DIR}/")
