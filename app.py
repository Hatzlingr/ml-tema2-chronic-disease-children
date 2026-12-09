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
    # TODO [Alif]: Tambahkan form input & load models/model_supervised.joblib + models/scaler.joblib
    # TODO [Anug]: Tambahkan fungsi Rule if-else berdasarkan ambang batas dari [Jon]
    # TODO [Jon]: Lengkapi teks rekomendasi kebijakan kesehatan & uji coba QA
    st.info(
        "Menunggu integrasi form prediksi ML ([Alif]), "
        "logika Rule if-else ([Anug]), dan teks rekomendasi kesehatan ([Jon])."
    )

    # --- Aturan & rekomendasi DSS [Jon] ---
    asma = st.number_input("Prevalensi Asma (%)", 0.0, 100.0, 8.5, 0.1)
    pneumonia = st.number_input("Prevalensi Pneumonia (%)", 0.0, 100.0, 5.8, 0.1)
    anemia = st.number_input("Prevalensi Anemia (%)", 0.0, 100.0, 26.2, 0.1)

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

    st.caption("Alat bantu keputusan tingkat wilayah, bukan diagnosis medis.")