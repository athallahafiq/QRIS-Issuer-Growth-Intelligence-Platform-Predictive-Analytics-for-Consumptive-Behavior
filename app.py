"""
Customer Consumptiveness Prediction Dashboard
Model: Logistic Regression
Author: Deployment untuk Klien Perusahaan
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go
from datetime import datetime


st.set_page_config(
    page_title="Customer Consumptiveness Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Sora:wght@600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Global */
    .stApp {
        background: radial-gradient(circle at 15% 0%, #eef4fb 0%, #f4f7fb 35%, #f7f9fc 100%);
    }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: transparent;}

    /* ---------------- HEADER ---------------- */
    .app-header {
        position: relative;
        overflow: hidden;
        padding: 2.2rem 2.4rem;
        background: linear-gradient(120deg, #0f2942 0%, #1e3a5f 35%, #2c5282 70%, #3182ce 100%);
        border-radius: 22px;
        margin-bottom: 1.8rem;
        box-shadow: 0 14px 34px rgba(20, 45, 80, 0.28);
    }
    .app-header::before {
        content: "";
        position: absolute;
        top: -60px; right: -60px;
        width: 240px; height: 240px;
        background: radial-gradient(circle, rgba(255,255,255,0.16) 0%, rgba(255,255,255,0) 70%);
        border-radius: 50%;
    }
    .app-header::after {
        content: "";
        position: absolute;
        bottom: -80px; left: 10%;
        width: 220px; height: 220px;
        background: radial-gradient(circle, rgba(99,179,237,0.25) 0%, rgba(255,255,255,0) 70%);
        border-radius: 50%;
    }
    .app-header .eyebrow {
        display: inline-block;
        color: #bfe0ff;
        background: rgba(255,255,255,0.12);
        border: 1px solid rgba(255,255,255,0.25);
        padding: 0.22rem 0.75rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        margin-bottom: 0.7rem;
    }
    .app-header h1 {
        font-family: 'Sora', sans-serif;
        color: #ffffff;
        font-size: 2.1rem;
        font-weight: 800;
        margin-bottom: 0.35rem;
        position: relative;
        z-index: 1;
    }
    .app-header p {
        color: #cfe3f7;
        font-size: 1rem;
        margin: 0;
        position: relative;
        z-index: 1;
        max-width: 640px;
    }

    /* ---------------- TOP METRIC STRIP ---------------- */
    .stat-chip {
        background: #ffffff;
        border-radius: 16px;
        padding: 1rem 1.2rem;
        border: 1px solid #eaf0f8;
        box-shadow: 0 4px 14px rgba(20, 45, 80, 0.06);
        display: flex;
        align-items: center;
        gap: 0.8rem;
        height: 100%;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
    }
    .stat-chip:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(20, 45, 80, 0.12);
    }
    .stat-chip .icon {
        font-size: 1.5rem;
        width: 44px; height: 44px;
        display: flex; align-items: center; justify-content: center;
        border-radius: 12px;
        flex-shrink: 0;
    }
    .stat-chip .label {
        font-size: 0.72rem;
        color: #8896a8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        margin-bottom: 0.1rem;
    }
    .stat-chip .value {
        font-size: 1.05rem;
        font-weight: 800;
        color: #1a202c;
    }

    /* ---------------- CARD ---------------- */
    .metric-card {
        background: #ffffff;
        border-radius: 18px;
        padding: 1.5rem 1.6rem;
        box-shadow: 0 4px 16px rgba(20, 45, 80, 0.07);
        border: 1px solid #edf2f7;
        height: 100%;
    }

    /* ---------------- RESULT BOX ---------------- */
    .result-box {
        position: relative;
        overflow: hidden;
        border-radius: 20px;
        padding: 2rem 2.2rem;
        text-align: center;
        box-shadow: 0 10px 28px rgba(0,0,0,0.10);
        animation: popIn 0.45s ease;
    }
    @keyframes popIn {
        0% { opacity: 0; transform: scale(0.94); }
        100% { opacity: 1; transform: scale(1); }
    }
    .result-low {
        background: linear-gradient(135deg, #e3fbe9 0%, #b8ecc9 100%);
        border: 1px solid #7fd99a;
    }
    .result-medium {
        background: linear-gradient(135deg, #fff8e1 0%, #ffe8a3 100%);
        border: 1px solid #f0c14b;
    }
    .result-high {
        background: linear-gradient(135deg, #ffe9e9 0%, #fbc4c4 100%);
        border: 1px solid #f08080;
    }
    .result-label {
        font-size: 0.82rem;
        letter-spacing: 1.6px;
        text-transform: uppercase;
        color: #5b6572;
        font-weight: 700;
    }
    .result-value {
        font-family: 'Sora', sans-serif;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0.35rem 0;
        color: #16202c;
        line-height: 1.1;
    }
    .result-sub {
        font-size: 0.98rem;
        color: #333;
    }
    .result-sub strong {
        font-size: 1.05rem;
    }

    /* ---------------- SECTION TITLES ---------------- */
    .section-title {
        font-family: 'Sora', sans-serif;
        font-size: 1.12rem;
        font-weight: 700;
        color: #1e3a5f;
        margin-bottom: 0.8rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #e2e8f0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* ---------------- SIDEBAR ---------------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1c2e 0%, #16273f 100%);
    }
    section[data-testid="stSidebar"] * {
        color: #eef2f7 !important;
    }
    section[data-testid="stSidebar"] .stSlider label,
    section[data-testid="stSidebar"] .stNumberInput label {
        color: #d7e3f2 !important;
        font-weight: 600;
        font-size: 0.9rem;
    }
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.12);
    }
    .sidebar-badge {
        background: rgba(49, 130, 206, 0.18);
        border: 1px solid rgba(99, 179, 237, 0.35);
        border-radius: 12px;
        padding: 0.7rem 0.9rem;
        margin-top: 0.4rem;
    }

    /* ---------------- BUTTON ---------------- */
    div.stButton > button {
        background: linear-gradient(135deg, #2c5282 0%, #3182ce 55%, #4299e1 100%);
        color: white;
        font-weight: 700;
        font-size: 1rem;
        border-radius: 12px;
        border: none;
        padding: 0.8rem 1.5rem;
        width: 100%;
        transition: all 0.2s ease;
        box-shadow: 0 6px 16px rgba(49, 130, 206, 0.30);
    }
    div.stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(49, 130, 206, 0.45);
    }
    div.stButton > button:active {
        transform: translateY(0px);
    }

    /* Download button */
    div.stDownloadButton > button {
        background: linear-gradient(135deg, #16a34a 0%, #22c55e 100%);
        color: white;
        font-weight: 700;
        border-radius: 12px;
        border: none;
        padding: 0.75rem 1.4rem;
        width: 100%;
        box-shadow: 0 6px 16px rgba(34, 197, 94, 0.28);
        transition: all 0.2s ease;
    }
    div.stDownloadButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 22px rgba(34, 197, 94, 0.4);
    }

    /* Dataframe */
    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }

    /* Expander */
    details {
        background: #ffffff;
        border-radius: 12px;
        border: 1px solid #edf2f7;
    }

    /* Info box */
    div[data-testid="stAlert"] {
        border-radius: 14px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    model = joblib.load("logistic_model.pkl")
    scaler = joblib.load("scaler.pkl")
    label_encoder = joblib.load("label_encoder.pkl")
    return model, scaler, label_encoder

try:
    model, scaler, le = load_artifacts()
except FileNotFoundError:
    st.error(
        "File model tidak ditemukan. Pastikan `logistic_model.pkl`, `scaler.pkl`, "
        "dan `label_encoder.pkl` berada di folder yang sama dengan `app.py`."
    )
    st.stop()

FEATURES = [
    "frekuensi_trx_per_week",
    "merchant_diversity",
    "mcc_diversity",
    "primer_ratio",
    "tersier_ratio",
    "premium_ratio",
]

FEATURE_LABELS = {
    "frekuensi_trx_per_week": "Frekuensi Transaksi / Minggu",
    "merchant_diversity": "Diversitas Merchant",
    "mcc_diversity": "Diversitas Kategori (MCC)",
    "primer_ratio": "Rasio Belanja Primer",
    "tersier_ratio": "Rasio Belanja Tersier",
    "premium_ratio": "Rasio Transaksi Premium",
}

FEATURE_ICONS = {
    "frekuensi_trx_per_week": "🔁",
    "merchant_diversity": "🏬",
    "mcc_diversity": "🗂️",
    "primer_ratio": "🛒",
    "tersier_ratio": "✨",
    "premium_ratio": "💎",
}

CLASS_COLOR_MAP = {
    "Low": "#22c55e",
    "Medium": "#f59e0b",
    "High": "#ef4444",
}

CLASS_ICON_MAP = {
    "Low": "🟢",
    "Medium": "🟡",
    "High": "🔴",
}


st.markdown("""
<div class="app-header">
    <div class="eyebrow">AI-POWERED CUSTOMER INTELLIGENCE</div>
    <h1>💳 Customer Consumptiveness Predictor</h1>
    <p>Dashboard prediksi tingkat konsumtivitas nasabah secara real-time menggunakan model
    Logistic Regression untuk bantu tim bisnis memahami perilaku belanja customer dengan lebih cepat dan akurat.</p>
</div>
""", unsafe_allow_html=True)


s1, s2, s3, s4 = st.columns(4)
stat_items = [
    (s1, "🧠", "#e6f0fb", "Model", "Logistic Regression"),
    (s2, "🎯", "#e6fbef", "Akurasi (Test Set)", "94.4%"),
    (s3, "📊", "#fef6e6", "Fitur Digunakan", f"{len(FEATURES)} Parameter"),
    (s4, "⚡", "#fbe6ee", "Status", "Siap Digunakan"),
]
for col, icon, bg, label, value in stat_items:
    with col:
        st.markdown(f"""
        <div class="stat-chip">
            <div class="icon" style="background:{bg};">{icon}</div>
            <div>
                <div class="label">{label}</div>
                <div class="value">{value}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<div style='height:1.3rem'></div>", unsafe_allow_html=True)


with st.sidebar:
    st.markdown("## 🧾 Input Parameter Customer")
    st.markdown("Atur nilai parameter transaksi customer di bawah ini, lalu klik **Prediksi**.")
    st.markdown("---")

    frekuensi_trx_per_week = st.number_input(
        f"{FEATURE_ICONS['frekuensi_trx_per_week']}  {FEATURE_LABELS['frekuensi_trx_per_week']}",
        min_value=0.0, max_value=500.0, value=10.0, step=1.0,
        help="Jumlah rata-rata transaksi customer per minggu"
    )

    merchant_diversity = st.slider(
        f"{FEATURE_ICONS['merchant_diversity']}  {FEATURE_LABELS['merchant_diversity']}",
        min_value=0.0, max_value=1.0, value=0.65, step=0.01,
        help="Rasio variasi merchant yang dikunjungi customer (0 = sangat homogen, 1 = sangat beragam)"
    )

    mcc_diversity = st.slider(
        f"{FEATURE_ICONS['mcc_diversity']}  {FEATURE_LABELS['mcc_diversity']}",
        min_value=0.0, max_value=1.0, value=0.30, step=0.01,
        help="Rasio variasi kategori merchant (MCC) yang digunakan customer"
    )

    primer_ratio = st.slider(
        f"{FEATURE_ICONS['primer_ratio']}  {FEATURE_LABELS['primer_ratio']}",
        min_value=0.0, max_value=1.0, value=0.35, step=0.01,
        help="Persentase belanja untuk kebutuhan primer"
    )

    tersier_ratio = st.slider(
        f"{FEATURE_ICONS['tersier_ratio']}  {FEATURE_LABELS['tersier_ratio']}",
        min_value=0.0, max_value=1.0, value=0.45, step=0.01,
        help="Persentase belanja untuk kebutuhan tersier / gaya hidup"
    )

    premium_ratio = st.slider(
        f"{FEATURE_ICONS['premium_ratio']}  {FEATURE_LABELS['premium_ratio']}",
        min_value=0.0, max_value=1.0, value=0.12, step=0.01,
        help="Persentase transaksi pada merchant kategori premium"
    )

    st.markdown("---")
    predict_btn = st.button("🔮 Prediksi Sekarang", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    <div class="sidebar-badge">
        <div style="font-size:0.75rem; opacity:0.85; letter-spacing:0.5px;">MODEL INFO</div>
        <div style="font-weight:700; margin-top:0.2rem;">Logistic Regression</div>
        <div style="font-size:0.85rem; opacity:0.9;">Akurasi test set: <strong>94.4%</strong></div>
    </div>
    """, unsafe_allow_html=True)


input_df = pd.DataFrame({
    "frekuensi_trx_per_week": [frekuensi_trx_per_week],
    "merchant_diversity": [merchant_diversity],
    "mcc_diversity": [mcc_diversity],
    "primer_ratio": [primer_ratio],
    "tersier_ratio": [tersier_ratio],
    "premium_ratio": [premium_ratio],
})


col_left, col_right = st.columns([1.1, 1.4], gap="large")

with col_left:
    st.markdown('<div class="section-title">📋 Ringkasan Input Customer</div>', unsafe_allow_html=True)
    display_df = input_df.T.reset_index()
    display_df.columns = ["Parameter", "Nilai"]
    display_df["Parameter"] = display_df["Parameter"].map(FEATURE_LABELS)
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Mini radar/bar visualization of current inputs
    radar_fig = go.Figure()
    radar_fig.add_trace(go.Scatterpolar(
        r=list(input_df.iloc[0].values / np.array([500, 1, 1, 1, 1, 1])) ,
        theta=[FEATURE_LABELS[f] for f in FEATURES],
        fill='toself',
        fillcolor='rgba(49, 130, 206, 0.25)',
        line=dict(color='#2c5282', width=2),
    ))
    radar_fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 1], showticklabels=False),
            bgcolor="rgba(0,0,0,0)",
        ),
        showlegend=False,
        height=300,
        margin=dict(l=40, r=40, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(size=11, family="Plus Jakarta Sans"),
    )
    st.plotly_chart(radar_fig, use_container_width=True)

    with st.expander("ℹ️ Penjelasan Parameter"):
        st.markdown("""
        - **Frekuensi Transaksi / Minggu**: intensitas transaksi customer.
        - **Diversitas Merchant**: seberapa beragam merchant yang dikunjungi.
        - **Diversitas Kategori (MCC)**: seberapa beragam kategori belanja.
        - **Rasio Belanja Primer**: proporsi belanja kebutuhan pokok.
        - **Rasio Belanja Tersier**: proporsi belanja gaya hidup / non-esensial.
        - **Rasio Transaksi Premium**: proporsi transaksi di merchant premium.
        """)

with col_right:
    st.markdown('<div class="section-title">🎯 Hasil Prediksi</div>', unsafe_allow_html=True)

    if predict_btn:
        input_scaled = scaler.transform(input_df)
        prediction = model.predict(input_scaled)
        prob = model.predict_proba(input_scaled)[0]

        predicted_class = le.inverse_transform(prediction)[0]
        prob_dict = {kelas: p for kelas, p in zip(le.classes_, prob)}

        result_class_map = {"Low": "result-low", "Medium": "result-medium", "High": "result-high"}
        box_class = result_class_map.get(predicted_class, "result-medium")
        confidence = prob_dict[predicted_class] * 100
        icon = CLASS_ICON_MAP.get(predicted_class, "⚪")

        st.markdown(f"""
        <div class="result-box {box_class}">
            <div class="result-label">Predicted Consumptiveness Tier</div>
            <div class="result-value">{icon} {predicted_class}</div>
            <div class="result-sub">Confidence: <strong>{confidence:.2f}%</strong></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Confidence gauge
        gauge_fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            number={'suffix': "%", 'font': {'size': 30, 'family': 'Sora'}},
            title={'text': "Confidence Level", 'font': {'size': 14}},
            gauge={
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': CLASS_COLOR_MAP.get(predicted_class, "#3182ce")},
                'bgcolor': "white",
                'borderwidth': 1,
                'bordercolor': "#e2e8f0",
                'steps': [
                    {'range': [0, 50], 'color': '#f7f9fc'},
                    {'range': [50, 80], 'color': '#eef2f7'},
                    {'range': [80, 100], 'color': '#e6f0fb'},
                ],
            }
        ))
        gauge_fig.update_layout(
            height=200,
            margin=dict(l=20, r=20, t=40, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans"),
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

        # Probability bar chart
        fig = go.Figure()
        classes_sorted = list(le.classes_)
        colors = [CLASS_COLOR_MAP.get(c, "#3182ce") for c in classes_sorted]
        values = [prob_dict[c] * 100 for c in classes_sorted]

        fig.add_trace(go.Bar(
            x=values,
            y=classes_sorted,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0), cornerradius=8),
            text=[f"{v:.2f}%" for v in values],
            textposition="outside",
        ))
        fig.update_layout(
            title=dict(text="Distribusi Probabilitas per Tier", font=dict(size=14, family="Sora")),
            xaxis=dict(title="Probability (%)", range=[0, 110], gridcolor="#eef2f7"),
            yaxis=dict(title=""),
            height=240,
            margin=dict(l=10, r=10, t=40, b=10),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(size=13, family="Plus Jakarta Sans"),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Probability table
        prob_table = pd.DataFrame({
            "Tier": [f"{CLASS_ICON_MAP.get(c,'')} {c}" for c in classes_sorted],
            "Probability": [f"{prob_dict[c]*100:.2f}%" for c in classes_sorted]
        })
        st.dataframe(prob_table, use_container_width=True, hide_index=True)

        # Download report
        report = input_df.copy()
        report["Predicted Tier"] = predicted_class
        for c in classes_sorted:
            report[f"Prob_{c}"] = prob_dict[c]
        report["Timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        csv = report.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Hasil Prediksi (CSV)",
            data=csv,
            file_name=f"prediksi_consumptiveness_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.markdown("""
        <div style="text-align:center; padding: 3rem 1rem; background:#ffffff; border-radius:18px;
                    border:1px dashed #cbd8e8; box-shadow: 0 4px 14px rgba(20,45,80,0.05);">
            <div style="font-size:2.8rem;">🔮</div>
            <div style="font-weight:700; color:#1e3a5f; margin-top:0.5rem; font-size:1.05rem;">
                Belum Ada Prediksi
            </div>
            <div style="color:#7c8ba0; font-size:0.9rem; margin-top:0.3rem;">
                Atur parameter customer di sidebar, lalu klik <strong>🔮 Prediksi Sekarang</strong> untuk melihat hasil.
            </div>
        </div>
        """, unsafe_allow_html=True)


st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
st.markdown("---")
st.caption("© 2026 Customer Consumptiveness Dashboard · Powered by Logistic Regression & Streamlit")