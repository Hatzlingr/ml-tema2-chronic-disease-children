import os
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Early Childhood Health Analytics - Tema 2",
    layout="wide",
)

DATA_PATH = os.path.join("data", "chronic_disease_children_trend.csv")
CLUSTER_PATH = os.path.join("data", "data_clustered.csv")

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
        # TODO [Anug]: Ganti placeholder di bawah dengan grafik garis interaktif Plotly
        st.info("Placeholder [Anug]: Grafik tren interaktif Plotly per provinsi & tahun.")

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
