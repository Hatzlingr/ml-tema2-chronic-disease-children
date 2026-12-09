# Panduan Pengerjaan — Alif (Fathir Alif)

**Proyek:** Machine Learning for Early Childhood Health Analytics — Tema 2  
**Repositori:** `ml-tema2-chronic-disease-children`  
**Fokus Tugas Tersisa:** Integrasi prediksi **Machine Learning (`models/model_supervised.joblib`)** ke **Tab 3 (`app.py`)** berdampingan dengan aturan Rule `if-else` dari Jon, serta merapikan teks markdown Bagian 4 di notebook.

---

## 1. Status Pekerjaan Saat Ini
- **Sudah selesai:**
  - Eksperimen perbandingan **Random Forest** vs **SVM (RBF)** dengan Stratified 5-Fold CV & Test Set (80:20).
  - Model terbaik (**SVM RBF**, CV Accuracy `97,50%`, CV F1-Score `0,9683`, ROC-AUC `1,0000`) sudah diekspor ke `models/model_supervised.joblib`.
  - Tabel evaluasi `data/supervised_cv_results.csv` & `data/supervised_test_results.csv` serta grafik `assets/supervised_confusion_matrix.png` & `assets/supervised_feature_importance.png` sudah ada di repo.
  - **Jon** sudah menambahkan input 3 prevalensi dan logika **Rule `if-else`** di Tab 3 (`app.py` baris 120–141).
- **Yang masih tersisa:**
  1. Memuat `models/model_supervised.joblib` di **Tab 3 (`app.py`)**, menambahkan input **`Province`** dan **`Year`** (wajib karena pipeline model menerima 5 fitur), lalu menampilkan **hasil prediksi kategori risiko ML + probabilitas tiap kelas** berdampingan dengan rekomendasi Rule dari Jon.
  2. Menghapus banner `st.info("Menunggu integrasi form prediksi ML...")` di `app.py` baris 115–118.
  3. Menghapus tulisan `*TODO [Alif]:*` pada sel Markdown **Bagian 4** di `notebook/Tema2_Clustering_Penyakit_Kronis.ipynb`.

---

## 2. Catatan Teknis Penting tentang `model_supervised.joblib`
> **WAJIB DIPERHATIKAN:** File `models/model_supervised.joblib` adalah **scikit-learn `Pipeline` lengkap** (`ColumnTransformer` berisi `OneHotEncoder` untuk `Province` + `StandardScaler` untuk fitur numerik, diikuti `SVC`).
> - **JANGAN** melakukan scaling manual lagi dengan `models/scaler.joblib` sebelum memanggil `model.predict(...)` karena akan menyebabkan *double scaling* dan prediksi menjadi salah!
> - Cukup kirim `pd.DataFrame` mentah dengan **5 kolom persis** sesuai urutan training:
>   `["Province", "Year", "Asthma_Prevalence_pct", "Pneumonia_Prevalence_pct", "Anemia_Prevalence_pct"]`.
> - Mapping output kelas (`Cluster_ID`):
>   - `0` → `Risiko Rendah`
>   - `1` → `Risiko Sedang`
>   - `2` → `Risiko Tinggi`
> - **Catatan versi `scikit-learn`:** Model diekspor dari Colab dengan `scikit-learn 1.8.0`. Jika muncul `InconsistentVersionWarning` saat menjalankan secara lokal atau di Streamlit Cloud, Anda bisa menyamakan versi dengan menuliskan `scikit-learn==1.8.0` di `requirements.txt` (atau melatih ulang `model_supervised.joblib` di versi yang sama).

---

## 3. Persiapan Git (Wajib Sebelum Edit)
Jalankan di terminal pada folder repositori `ml-tema2-chronic-disease-children`:

```bash
git checkout main
git pull origin main
git checkout -b feat/alif-tab3-ml-dss
```

> **Catatan koordinasi:** Jangan mengubah kode di `with tab1:` maupun `with tab2:` agar tidak bentrok dengan Anug dan Aporla. Pertahankan juga ambang batas & teks rekomendasi Rule dari **Jon** di Tab 3 (`Anemia >= 28.0`, `Asma >= 10.0`, `Pneumonia >= 7.0`).

---

## 4. Tugas 1 — Integrasikan Prediksi ML di `app.py` (Tab 3)

1. Di bagian atas `app.py` (sekitar baris 1–16), tambahkan `import joblib`, path model, dan fungsi loader ber-cache:

```python
import joblib
```

Tambahkan di bawah `CLUSTER_PATH`:

```python
MODEL_PATH = os.path.join("models", "model_supervised.joblib")

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)
```

2. Ganti seluruh isi blok **Tab 3** (`app.py` **baris 109–141**) dengan kode integrasi lengkap **Rule + Machine Learning** berikut:

```python
# --- TAB 3: DSS BERBASIS RULE & ML [Alif + Anug + Jon] ---
with tab3:
    st.subheader("Sistem Pendukung Keputusan (Rule + Machine Learning)")
    st.write(
        "Masukkan profil indikator penyakit suatu provinsi untuk memperoleh "
        "**prediksi kategori risiko otomatis (Model SVM RBF)** sekaligus "
        "**peringatan & rekomendasi kebijakan berbasis aturan (Rule-Based DSS)**."
    )

    with st.form("dss_input_form"):
        c1, c2 = st.columns(2)
        with c1:
            prov_input = st.selectbox(
                "Provinsi (atau pilih 'Lainnya' untuk wilayah baru)",
                options=provinsi_list + ["Lainnya (Provinsi Baru)"],
                index=0,
            )
            tahun_input = st.number_input("Tahun Pengamatan", min_value=2015, max_value=2035, value=2024, step=1)
        with c2:
            asma = st.number_input("Prevalensi Asma (%)", min_value=0.0, max_value=100.0, value=8.5, step=0.1)
            pneumonia = st.number_input("Prevalensi Pneumonia (%)", min_value=0.0, max_value=100.0, value=5.8, step=0.1)
            anemia = st.number_input("Prevalensi Anemia (%)", min_value=0.0, max_value=100.0, value=26.2, step=0.1)

        submitted = st.form_submit_button("Prediksi Risiko & Analisis DSS", type="primary")

    if submitted:
        col_ml, col_rule = st.columns(2)

        # --- 1. PREDIKSI MACHINE LEARNING (SVM RBF) [Alif] ---
        with col_ml:
            st.markdown("### 1. Hasil Prediksi Machine Learning (SVM RBF)")
            if os.path.exists(MODEL_PATH):
                model = load_model(MODEL_PATH)
                input_df = pd.DataFrame([{
                    "Province": prov_input,
                    "Year": int(tahun_input),
                    "Asthma_Prevalence_pct": float(asma),
                    "Pneumonia_Prevalence_pct": float(pneumonia),
                    "Anemia_Prevalence_pct": float(anemia),
                }])

                pred_id = int(model.predict(input_df)[0])
                probas = model.predict_proba(input_df)[0]

                label_map = {
                    0: "Risiko Rendah",
                    1: "Risiko Sedang",
                    2: "Risiko Tinggi",
                }
                pred_label = label_map[pred_id]
                confidence = probas[pred_id] * 100

                if pred_id == 2:
                    st.error(f"**Kategori Prediksi:** {pred_label} (Keyakinan: {confidence:.1f}%)")
                elif pred_id == 1:
                    st.warning(f"**Kategori Prediksi:** {pred_label} (Keyakinan: {confidence:.1f}%)")
                else:
                    st.success(f"**Kategori Prediksi:** {pred_label} (Keyakinan: {confidence:.1f}%)")

                proba_df = pd.DataFrame({
                    "Kategori Risiko": ["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"],
                    "Probabilitas (%)": [round(p * 100, 2) for p in probas],
                })
                st.dataframe(proba_df, use_container_width=True, hide_index=True)
            else:
                st.warning("File `models/model_supervised.joblib` tidak ditemukan.")

        # --- 2. ATURAN & REKOMENDASI RULE-BASED DSS [Jon] ---
        with col_rule:
            st.markdown("### 2. Evaluasi Aturan & Rekomendasi Kebijakan (Rule)")
            aktif = 0
            if anemia >= 28.0:
                aktif += 1
                st.warning("ANEMIA TINGGI: Prioritaskan gizi anak: makanan kaya zat besi, skrining hemoglobin, dan suplementasi sesuai anjuran tenaga kesehatan.")
            if asma >= 10.0:
                aktif += 1
                st.warning("ASMA TINGGI: Jauhkan anak dari asap rokok dan alergen, pantau kualitas udara, serta perkuat layanan asma di puskesmas.")
            if pneumonia >= 7.0:
                aktif += 1
                st.warning("PNEUMONIA TINGGI: Perluas imunisasi PCV, deteksi dini tanda napas cepat, serta perbaiki ventilasi dan sanitasi rumah.")

            if aktif >= 2:
                st.error("PRIORITAS INTERVENSI TERPADU: Wilayah ini membutuhkan penanganan lintas program secara bersamaan.")
            elif aktif == 0:
                st.success("PEMANTAUAN RUTIN: Pertahankan Posyandu, imunisasi dasar lengkap, dan perilaku hidup bersih dan sehat.")

    # Ringkasan performa model & Feature Importance
    with st.expander("Lihat Perbandingan Evaluasi Model (RF vs SVM) & Feature Importance"):
        cv_path = os.path.join("data", "supervised_cv_results.csv")
        if os.path.exists(cv_path):
            st.markdown("**Hasil Stratified 5-Fold Cross-Validation (Data Latih):**")
            st.dataframe(pd.read_csv(cv_path), use_container_width=True, hide_index=True)
        fi_img = os.path.join("assets", "supervised_feature_importance.png")
        if os.path.exists(fi_img):
            st.image(fi_img, caption="Feature Importance Random Forest & Permutation Importance", use_container_width=True)

    st.caption("Alat bantu keputusan tingkat wilayah, bukan diagnosis medis.")
```

---

## 5. Tugas 2 — Rapikan Teks Markdown Bagian 4 di Notebook
Buka `notebook/Tema2_Clustering_Penyakit_Kronis.ipynb` (Cell 18 — Bagian 4):
- Ganti teks `*TODO [Alif]:* ...` menjadi ringkasan singkat bahwa evaluasi Stratified 5-Fold CV, Test Set, Confusion Matrix, Feature Importance, dan export `models/model_supervised.joblib` (SVM RBF) telah selesai.

---

## 6. Cara Uji Lokal & Checklist Verifikasi
```bash
streamlit run app.py
```

Lakukan **4 skenario uji coba** berikut di Tab 3:
- [ ] **Skenario Risiko Tinggi:** `Province = Jawa Tengah`, `Year = 2024`, `Asma = 11.2`, `Pneumonia = 4.2`, `Anemia = 30.0` → ML memprediksi **Risiko Tinggi** + Rule memicu **ASMA TINGGI**, **ANEMIA TINGGI**, dan **PRIORITAS INTERVENSI TERPADU**.
- [ ] **Skenario Risiko Sedang:** `Province = DKI Jakarta`, `Year = 2024`, `Asma = 7.4`, `Pneumonia = 10.0`, `Anemia = 20.5` → ML memprediksi **Risiko Sedang** + Rule memicu **PNEUMONIA TINGGI**.
- [ ] **Skenario Risiko Rendah + Waspada Anemia (Kasus Bali):** `Province = Bali`, `Year = 2024`, `Asma = 6.8`, `Pneumonia = 6.5`, `Anemia = 31.0` → ML memprediksi **Risiko Rendah**, namun Rule tetap memberi peringatan **ANEMIA TINGGI** *(membuktikan nilai tambah pendekatan hibrida Rule + ML)*.
- [ ] **Skenario Provinsi Baru (`Lainnya (Provinsi Baru)`):** Pastikan `OneHotEncoder(handle_unknown='ignore')` tetap memprediksi tanpa error!

---

## 7. Commit & Push ke GitHub
```bash
git status
git add app.py notebook/Tema2_Clustering_Penyakit_Kronis.ipynb
git commit -m "Integrasi prediksi SVM RBF dan probabilitas ML di Tab 3 DSS"
git push -u origin feat/alif-tab3-ml-dss
```

Buat **Pull Request** ke branch `main` dan kabari **Anug** untuk integrasi akhir serta **Jon** untuk QA.
