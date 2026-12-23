"""Otel Rezervasyonu İptal Tahmini — Streamlit web uygulaması.

Çalıştırma (proje kök klasöründen):
    streamlit run app/app.py
"""

import streamlit as st

st.set_page_config(page_title="Rezervasyon İptal Tahmini", page_icon=":material/hotel:", layout="wide")

sayfalar = st.navigation([
    st.Page("sayfalar/tahmin.py", title="İptal Tahmini", icon=":material/online_prediction:", default=True),
    st.Page("sayfalar/model_karsilastirma.py", title="Model Karşılaştırma", icon=":material/leaderboard:"),
    st.Page("sayfalar/veri_analizi.py", title="Veri Analizi", icon=":material/bar_chart:"),
])

with st.sidebar:
    st.markdown("### Hakkında")
    st.caption(
        "Bir otel rezervasyonunun iptal edilme olasılığını, rezervasyon anında bilinen bilgilere göre "
        "tahmin eden makine öğrenmesi uygulaması."
    )
    st.caption(
        "**Model:** Random Forest  \n"
        "**Veri:** [Hotel booking demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand), "
        "Portekiz'deki iki otel, 2015–2017"
    )

sayfalar.run()
