# Machine Learning for Early Childhood Health Analytics — Tema 2

**Clustering Provinsi di Indonesia Berdasarkan Penyakit Kronis Anak**

Projek Tugas Akhir Mata Kuliah **Pembelajaran Mesin (Semester Ganjil 2026)**
Jurusan Teknik Informatika, Fakultas Ilmu Komputer, Universitas Sriwijaya
Dosen Pengampu: **Rizki Kurniati, M.T.**

---

## Anggota Kelompok

| Nama             | Peran Utama                                                                                      |
| ---------------- | ------------------------------------------------------------------------------------------------ |
| **Amir**   | Data Preparation, EDA Dasar, UI Dasar Dashboard & Slide Presentasi                               |
| **Aporla** | Preprocessing (`StandardScaler`), Unsupervised Learning (**K-Means**) & Tab Cluster      |
| **Alif**   | Supervised Learning (**Random Forest & SVM**), 5-Fold CV, Feature Importance & Prediksi ML |
| **Anug**   | Visualisasi Tren, Logika Rule DSS (`if-else`), Integrasi `app.py` & Lampiran Kode/Grafik     |
| **Jon**    | Riset Kesehatan, Aturan Medis DSS, Analisis Faktor Risiko, Finishing Laporan & Jurnal IEEE       |

---

## Ringkasan Metodologi (3 Model Inti)

1. **Unsupervised Learning — K-Means**: Mengelompokkan provinsi/tahun berdasarkan prevalensi Asma, Pneumonia, dan Anemia anak (evaluasi: Elbow Method, Silhouette Score, Davies–Bouldin Index).
2. **Supervised Learning — Random Forest vs SVM (`SVC`)**: Memprediksi kategori risiko wilayah baru & menganalisis faktor dominan melalui *Feature Importance* (evaluasi: Stratified 5-Fold CV, Accuracy, Precision, Recall, F1-Score, ROC/AUC).
3. **Prototype & DSS**: Dashboard analitik & Sistem Pendukung Keputusan sederhana berbasis **Rule (`if-else`) + Machine Learning** menggunakan **Streamlit**.

---

## Struktur Repositori

```text
ml-tema2-chronic-disease-children/
├── data/
│   ├── chronic_disease_children_trend.csv      # Dataset bersih (54 baris x 5 kolom) [Amir]
│   └── data_clustered.csv                      # Output clustering (ditambahkan Aporla)
├── models/
│   ├── scaler.joblib                           # StandardScaler (ditambahkan Aporla)
│   └── model_supervised.joblib                 # Model terbaik RF/SVM (ditambahkan Alif)
├── notebook/
│   └── Tema2_Clustering_Penyakit_Kronis.ipynb  # Notebook eksperimen Google Colab
├── assets/                                     # Grafik PNG 300 DPI & screenshot prototype
├── app.py                                      # Aplikasi Streamlit (3 tab: Dashboard, Cluster, DSS)
├── requirements.txt                            # Daftar dependency Python
└── README.md
```

---

## Cara Menjalankan Prototype Secara Lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud

1. Push repositori ini ke GitHub (Public).
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repositori ini, branch `main`, dan main file path `app.py`.
3. Klik **Deploy**.
