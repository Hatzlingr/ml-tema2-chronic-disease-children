import os
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Early Childhood Health Analytics - Tema 2",
    layout="wide",
)

DATA_PATH = os.path.join("data", "chronic_disease_children_trend.csv")
CLUSTER_PATH = os.path.join("data", "data_clustered.csv")
MODEL_PATH = os.path.join("models", "model_supervised.joblib")

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

df = load_data(DATA_PATH)

# =========================================================
# HEADER & SIDEBAR FILTER — [Bagian Amir]
# =========================================================
st.title("Dashboard & DSS Clustering Penyakit Kronis Anak di Indonesia")
st.caption(
    "Tema 2: Analisis Tren & Pemetaan Risiko Provinsi "
    "(Asma, Pneumonia, Anemia) Periode 2015–2023"
)

st.sidebar.header("Filter Data")
provinsi_list = sorted(df["Province"].unique())
selected_prov = st.sidebar.multiselect(
    "Pilih Provinsi",
    options=provinsi_list,
    default=provinsi_list,
)

min_year, max_year = int(df["Year"].min()), int(df["Year"].max())
selected_year = st.sidebar.slider(
    "Rentang Tahun",
    min_value=min_year,
    max_value=max_year,
    value=(min_year, max_year),
)

df_filtered = df[
    (df["Province"].isin(selected_prov))
    & (df["Year"].between(selected_year[0], selected_year[1]))
]

# =========================================================
# 3 TAB UTAMA PROTOTYPE
# =========================================================
tab1, tab2, tab3 = st.tabs([
    "1. Dashboard Analitik",
    "2. Clustering Provinsi (K-Means)",
    "3. DSS Prediksi & Rekomendasi (Rule + ML)",
])

# --- TAB 1: DASHBOARD ANALITIK [Amir + Anug] ---
with tab1:
    if df_filtered.empty:
        st.warning("Pilih minimal 1 provinsi pada filter sidebar.")
    else:
        col1, col2, col3 = st.columns(3)
        col1.metric("Rata-rata Asma (%)", f"{df_filtered['Asthma_Prevalence_pct'].mean():.2f}%")
        col2.metric("Rata-rata Pneumonia (%)", f"{df_filtered['Pneumonia_Prevalence_pct'].mean():.2f}%")
        col3.metric("Rata-rata Anemia (%)", f"{df_filtered['Anemia_Prevalence_pct'].mean():.2f}%")

        st.divider()
        st.subheader("Visualisasi Tren Penyakit (2015–2023)")

        disease_map = {
            "Asma (%)": "Asthma_Prevalence_pct",
            "Pneumonia (%)": "Pneumonia_Prevalence_pct",
            "Anemia (%)": "Anemia_Prevalence_pct",
        }
        selected_disease_label = st.selectbox(
            "Pilih Indikator Penyakit untuk Grafik Tren",
            options=list(disease_map.keys()),
            index=0,
        )
        selected_disease_col = disease_map[selected_disease_label]

        fig_trend = px.line(
            df_filtered.sort_values(["Province", "Year"]),
            x="Year",
            y=selected_disease_col,
            color="Province",
            markers=True,
            title=f"Tren Prevalensi {selected_disease_label} per Provinsi ({selected_year[0]}–{selected_year[1]})",
            labels={
                "Year": "Tahun",
                selected_disease_col: f"Prevalensi {selected_disease_label}",
                "Province": "Provinsi",
            },
        )
        fig_trend.update_layout(
            xaxis=dict(dtick=1),
            hovermode="x unified",
            legend_title_text="Provinsi",
        )
        st.plotly_chart(fig_trend, use_container_width=True)

        st.subheader("Perbandingan Rata-Rata Prevalensi Antarprovinsi")
        avg_prov = (
            df_filtered.groupby("Province", as_index=False)[
                ["Asthma_Prevalence_pct", "Pneumonia_Prevalence_pct", "Anemia_Prevalence_pct"]
            ]
            .mean()
            .rename(columns={
                "Asthma_Prevalence_pct": "Asma (%)",
                "Pneumonia_Prevalence_pct": "Pneumonia (%)",
                "Anemia_Prevalence_pct": "Anemia (%)",
            })
        )
        avg_long = avg_prov.melt(
            id_vars="Province",
            var_name="Penyakit",
            value_name="Rata-Rata Prevalensi (%)",
        )
        fig_bar = px.bar(
            avg_long,
            x="Province",
            y="Rata-Rata Prevalensi (%)",
            color="Penyakit",
            barmode="group",
            text_auto=".2f",
            title="Rata-Rata Prevalensi Asma, Pneumonia, dan Anemia per Provinsi",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        st.subheader("Tabel Data Prevalensi")
        st.dataframe(df_filtered, use_container_width=True)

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

        if df_cluster_filtered.empty:
            st.warning("Pilih minimal 1 provinsi pada filter sidebar.")
        else:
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

    # --- Teks profil cluster [Jon] ---
    st.markdown("""
#### Risiko Rendah (Cluster 0, 22 observasi)
Asma 7,06% | Pneumonia 5,21% | Anemia 26,72%

Didominasi Jawa Timur (9 dari 9 tahun), Bali (8 tahun), dan Sumatera Selatan (5 tahun). Rata-rata asma paling rendah. Risiko rendah bukan berarti bebas masalah: anemia di Bali rata-rata 31,12% dan perlu perhatian khusus.

#### Risiko Sedang: Waspada Pneumonia (Cluster 1, 13 observasi)
Asma 7,63% | Pneumonia 9,32% | Anemia 21,43%

Didominasi DKI Jakarta (9 dari 9 tahun) dan Sumatera Selatan (4 tahun). Pneumonia menjadi tantangan utama, sehingga imunisasi PCV, deteksi dini, dan kualitas udara perlu diprioritaskan.

#### Risiko Tinggi: Asma dan Anemia (Cluster 2, 19 observasi)
Asma 10,81% | Pneumonia 3,97% | Anemia 28,81%

Didominasi Jawa Barat dan Jawa Tengah (masing-masing 9 dari 9 tahun), serta Bali (1 tahun). Asma dan anemia paling tinggi, sehingga penanganan pernapasan dan perbaikan gizi perlu berjalan bersamaan.
""")
    st.caption("Tingkat risiko bersifat relatif antar data yang dianalisis, bukan standar klinis.")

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