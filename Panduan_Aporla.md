# Panduan Pengerjaan — Aporla (Rama Alfira)

**Proyek:** Machine Learning for Early Childhood Health Analytics — Tema 2  
**Repositori:** `ml-tema2-chronic-disease-children`  
**Fokus Tugas Tersisa:** Visualisasi **Scatter Plot PCA 2D** & **Tabel Ringkasan 6 Provinsi** di **Tab 2 (`app.py`)**, serta merapikan teks markdown Bagian 3 di notebook.

---

## 1. Status Pekerjaan Saat Ini
- **Sudah selesai:**
  - `StandardScaler` (`models/scaler.joblib`) dan K-Means (`K = 2, 3, 4`, terpilih `K = 3` dengan Silhouette `0,4218`, DBI `0,9435`, PCA 2D `81,04%` varians).
  - File output `data/data_clustered.csv` (54 baris × 9 kolom) sudah tersedia di repo.
  - Grafik `assets/kmeans_evaluasi_k.png`, `assets/kmeans_pca_2d_cluster.png`, dan `assets/kmeans_profil_cluster.png` sudah diekspor 300 DPI.
  - **Jon** sudah menambahkan teks narasi profil Risiko Rendah / Sedang / Tinggi di bawah Tab 2 (`app.py` baris 90–107).
- **Yang masih tersisa:**
  1. Menambahkan **Scatter Plot PCA 2D interaktif (Plotly)** dan **Tabel Ringkasan Cluster Dominan 6 Provinsi** di **Tab 2 (`app.py` baris 77–89)**.
  2. *(Opsional)* Menampilkan grafik evaluasi K (`assets/kmeans_evaluasi_k.png`) di expander Tab 2 agar penguji dapat melihat bukti Elbow, Silhouette, dan DBI langsung di dashboard.
  3. Menghapus tulisan `*TODO [Aporla]:*` pada sel Markdown **Bagian 3** di `notebook/Tema2_Clustering_Penyakit_Kronis.ipynb`.

---

## 2. Persiapan Git (Wajib Sebelum Edit)
Jalankan di terminal pada folder repositori `ml-tema2-chronic-disease-children`:

```bash
git checkout main
git pull origin main
git checkout -b feat/aporla-tab2-cluster
```

> **Penting:**
> - **JANGAN menghapus** bagian `# --- Teks profil cluster [Jon] ---` di `app.py` baris 90–107.
> - Jangan mengubah kode di dalam `with tab1:` maupun `with tab3:` agar tidak bentrok dengan Anug dan Alif.

---

## 3. Tugas 1 — Lengkapi Tab 2 (`app.py`)

1. Pastikan `plotly.express` sudah di-import di bagian atas `app.py` (cek baris 1–5; jika belum ada, tambahkan):

```python
import plotly.express as px
```

2. Cari blok **Tab 2** di `app.py` (**baris 76–89**):

```python
# --- TAB 2: CLUSTERING PROVINSI [Aporla + Jon] ---
with tab2:
    st.subheader("Hasil Pengelompokan Provinsi (K-Means)")
    if os.path.exists(CLUSTER_PATH):
        df_cluster = load_data(CLUSTER_PATH)
        st.dataframe(df_cluster, use_container_width=True)
        # TODO [Aporla]: Tambahkan scatter plot PCA 2D & tabel ringkasan 6 provinsi
        # TODO [Jon]: Tambahkan teks penjelasan profil Risiko Rendah / Sedang / Tinggi
    else:
        st.info(
            "Menunggu file `data/data_clustered.csv` dari [Aporla] "
            "dan narasi profil cluster dari [Jon]."
        )
```

3. Ganti blok di dalam `if os.path.exists(CLUSTER_PATH):` menjadi kode berikut (tetap biarkan teks profil cluster dari Jon di bawahnya!):

```python
# --- TAB 2: CLUSTERING PROVINSI [Aporla + Jon] ---
with tab2:
    st.subheader("Hasil Pengelompokan Provinsi (K-Means, K = 3)")
    if os.path.exists(CLUSTER_PATH):
        df_cluster = load_data(CLUSTER_PATH)

        # Terapkan filter sidebar agar Tab 2 juga responsif
        df_cluster_filtered = df_cluster[
            (df_cluster["Province"].isin(selected_prov))
            & (df_cluster["Year"].between(selected_year[0], selected_year[1]))
        ]

        # Metrik ringkasan kualitas model K-Means (K = 3)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah Cluster (K)", "3")
        m2.metric("Silhouette Score", "0,4218")
        m3.metric("Davies–Bouldin Index", "0,9435")
        m4.metric("Total Varians PCA 2D", "81,04%")

        st.divider()

        # 1. Scatter Plot PCA 2D Interaktif
        st.markdown("#### Visualisasi Sebaran Cluster (PCA 2D)")
        color_map = {
            "Risiko Rendah": "#2ca02c",
            "Risiko Sedang": "#ff7f0e",
            "Risiko Tinggi": "#d62728",
        }
        fig_pca = px.scatter(
            df_cluster_filtered,
            x="PCA_1",
            y="PCA_2",
            color="Cluster_Label",
            color_discrete_map=color_map,
            category_orders={"Cluster_Label": ["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"]},
            hover_data={
                "Province": True,
                "Year": True,
                "Asthma_Prevalence_pct": ":.2f",
                "Pneumonia_Prevalence_pct": ":.2f",
                "Anemia_Prevalence_pct": ":.2f",
                "PCA_1": ":.2f",
                "PCA_2": ":.2f",
            },
            title="Sebaran Observasi Provinsi-Tahun pada Bidang PCA 2D",
            labels={
                "PCA_1": "PCA 1 (58,6% varians)",
                "PCA_2": "PCA 2 (22,4% varians)",
                "Cluster_Label": "Kategori Risiko",
            },
        )
        fig_pca.update_traces(marker=dict(size=11, line=dict(width=1, color="black")))
        st.plotly_chart(fig_pca, use_container_width=True)

        # 2. Tabel Ringkasan 6 Provinsi (Rata-Rata & Cluster Dominan)
        st.markdown("#### Ringkasan Cluster Dominan per Provinsi (2015–2023)")
        prov_summary = (
            df_cluster_filtered.groupby("Province")
            .agg(
                Rata_Asma_pct=("Asthma_Prevalence_pct", "mean"),
                Rata_Pneumonia_pct=("Pneumonia_Prevalence_pct", "mean"),
                Rata_Anemia_pct=("Anemia_Prevalence_pct", "mean"),
                Cluster_Dominan=("Cluster_Label", lambda s: s.mode()[0]),
                Jumlah_Tahun=("Year", "count"),
            )
            .round(2)
            .reset_index()
            .rename(columns={
                "Province": "Provinsi",
                "Rata_Asma_pct": "Rata-Rata Asma (%)",
                "Rata_Pneumonia_pct": "Rata-Rata Pneumonia (%)",
                "Rata_Anemia_pct": "Rata-Rata Anemia (%)",
                "Cluster_Dominan": "Cluster Dominan",
                "Jumlah_Tahun": "Jumlah Tahun",
            })
        )
        st.dataframe(prov_summary, use_container_width=True, hide_index=True)

        # 3. Expander Grafik Evaluasi K & Data Lengkap
        with st.expander("Lihat Grafik Evaluasi K (Elbow, Silhouette, DBI) & Tabel Lengkap"):
            eval_img = os.path.join("assets", "kmeans_evaluasi_k.png")
            if os.path.exists(eval_img):
                st.image(eval_img, caption="Evaluasi K-Means untuk K = 2, 3, dan 4", use_container_width=True)
            st.dataframe(df_cluster_filtered, use_container_width=True, hide_index=True)
    else:
        st.warning("File `data/data_clustered.csv` tidak ditemukan.")
```

*(Biarkan blok `# --- Teks profil cluster [Jon] ---` tetap ada tepat di bawah blok `else:` tersebut.)*

---

## 4. Tugas 2 — Rapikan Teks Markdown Bagian 3 di Notebook
Buka `notebook/Tema2_Clustering_Penyakit_Kronis.ipynb` (Cell 13 — Bagian 3):
- Ganti teks `*TODO [Aporla]:* ...` menjadi deskripsi singkat bahwa tahapan normalisasi `StandardScaler`, evaluasi `K-Means (K = 2, 3, 4)`, proyeksi PCA 2D, dan export `data/data_clustered.csv` serta `models/scaler.joblib` telah selesai dilakukan.
- Hapus baris komentar `# TODO [Aporla]: ...` di baris pertama Cell 14.

---

## 5. Cara Uji Lokal & Checklist Verifikasi
```bash
streamlit run app.py
```

Pastikan semua poin berikut berjalan dengan benar:
- [ ] Tab 2 menampilkan 4 kartu metrik evaluasi (`K=3`, Silhouette `0,4218`, DBI `0,9435`, PCA `81,04%`).
- [ ] Scatter plot PCA 2D tampil berwarna hijau (`Risiko Rendah`), oranye (`Risiko Sedang`), merah (`Risiko Tinggi`), dan saat kursor diarahkan (*hover*) muncul detail Provinsi, Tahun, Asma, Pneumonia, dan Anemia.
- [ ] Tabel ringkasan menampilkan 6 provinsi beserta rata-rata prevalensi dan `Cluster Dominan` yang sesuai (`Jawa Barat` & `Jawa Tengah` = Risiko Tinggi, `DKI Jakarta` = Risiko Sedang, `Jawa Timur`, `Bali`, `Sumatera Selatan` = Risiko Rendah).
- [ ] Teks profil cluster dari **Jon** tetap tampil rapi di bawahnya.

---

## 6. Commit & Push ke GitHub
```bash
git status
git add app.py notebook/Tema2_Clustering_Penyakit_Kronis.ipynb
git commit -m "Tambah scatter plot PCA 2D dan tabel ringkasan cluster di Tab 2"
git push -u origin feat/aporla-tab2-cluster
```
biar aku yang push manual di github
Buat **Pull Request** ke branch `main` dan kabari **Anug** untuk integrasi akhir.
