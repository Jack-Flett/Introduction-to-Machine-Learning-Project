"""İptal Tahmini sayfası: rezervasyon bilgilerini alır, iptal olasılığını ve etkili faktörleri gösterir."""

from datetime import date, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from yardimci import AYLAR_EN, etiket, model_yukle, risk_seviyesi, secenekler, tahmini_acikla

model = model_yukle()
sec = secenekler()
BUGUN = date.today()

# ------------------------------------------------------------------ varsayılan değerler ve örnekler
VARSAYILAN = {
    "otel": "City Hotel", "rez_tarihi": BUGUN, "varis": BUGUN + timedelta(days=30),
    "ayrilis": BUGUN + timedelta(days=33), "yetiskin": 2, "cocuk": 0, "bebek": 0, "yemek": "BB",
    "oda": "A", "ulke": "PRT", "segment": "Online TA", "kanal": "TA/TO", "musteri": "Transient",
    "depozito": "No Deposit", "acente": 9, "sirket": False, "fiyat": 100.0, "ozel_istek": 0,
    "bekleme": 0, "tekrar": False, "onceki_iptal": 0, "onceki_basarili": 0,
}
ORNEKLER = {
    "Yüksek riskli örnek": {
        "varis": BUGUN + timedelta(days=200), "ayrilis": BUGUN + timedelta(days=203),
        "fiyat": 140.0, "onceki_iptal": 1,
    },
    "Düşük riskli örnek": {
        "otel": "Resort Hotel", "varis": BUGUN + timedelta(days=5), "ayrilis": BUGUN + timedelta(days=12),
        "ulke": "GBR", "segment": "Direct", "kanal": "Direct", "acente": "yok", "tekrar": True,
        "onceki_basarili": 3, "ozel_istek": 2, "fiyat": 75.0,
    },
}

for anahtar, deger in VARSAYILAN.items():
    st.session_state.setdefault(anahtar, deger)


def ornek_yukle(ad):
    st.session_state.update(VARSAYILAN)
    st.session_state.update(ORNEKLER.get(ad, {}))
    st.session_state.pop("sonuc", None)


def gece_sayilari(varis, ayrilis):
    """Konaklama gecelerini hafta sonu (Cumartesi/Pazar geceleri) ve hafta içi olarak ayırır."""
    geceler = [varis + timedelta(days=i) for i in range((ayrilis - varis).days)]
    hafta_sonu = sum(g.weekday() >= 5 for g in geceler)
    return hafta_sonu, len(geceler) - hafta_sonu


# ------------------------------------------------------------------ başlık
st.title("Rezervasyon İptal Tahmini")
st.write(
    "Rezervasyon bilgilerini girin. Model, rezervasyonun iptal edilme olasılığını ve bu tahmine en çok etki "
    "eden faktörleri gösterir. Tüm bilgiler rezervasyon anında bilinen bilgilerdir."
)

butonlar = st.container(horizontal=True)
butonlar.button("Yüksek riskli örnek", on_click=ornek_yukle, args=("Yüksek riskli örnek",), icon=":material/trending_up:")
butonlar.button("Düşük riskli örnek", on_click=ornek_yukle, args=("Düşük riskli örnek",), icon=":material/trending_down:")
butonlar.button("Formu sıfırla", on_click=ornek_yukle, args=("",), icon=":material/restart_alt:")

# ------------------------------------------------------------------ form
with st.form("rezervasyon_formu"):
    k1, k2, k3 = st.columns(3)

    with k1:
        st.subheader("Konaklama")
        st.radio("Otel", ["City Hotel", "Resort Hotel"], key="otel", format_func=lambda v: etiket("hotel", v),
                 horizontal=True)
        st.date_input("Rezervasyon tarihi", key="rez_tarihi", format="DD.MM.YYYY")
        st.date_input("Giriş tarihi", key="varis", format="DD.MM.YYYY")
        st.date_input("Çıkış tarihi", key="ayrilis", format="DD.MM.YYYY")
        m1, m2, m3 = st.columns(3)
        m1.number_input("Yetişkin", 0, 10, key="yetiskin")
        m2.number_input("Çocuk", 0, 10, key="cocuk")
        m3.number_input("Bebek", 0, 10, key="bebek")
        st.selectbox("Yemek paketi", sec["meal"], key="yemek", format_func=lambda v: etiket("meal", v))
        st.selectbox("Oda tipi", sec["reserved_room_type"], key="oda", format_func=lambda v: f"Oda tipi {v}",
                     help="Veri setinde oda tipleri gizlilik nedeniyle harf kodlarıyla verilmiştir.")

    with k2:
        st.subheader("Rezervasyon")
        st.selectbox("Pazar segmenti", sec["market_segment"], key="segment",
                     format_func=lambda v: etiket("market_segment", v))
        st.selectbox("Dağıtım kanalı", sec["distribution_channel"], key="kanal",
                     format_func=lambda v: etiket("distribution_channel", v))
        st.selectbox("Müşteri tipi", sec["customer_type"], key="musteri",
                     format_func=lambda v: etiket("customer_type", v))
        st.selectbox("Depozito türü", sec["deposit_type"], key="depozito",
                     format_func=lambda v: etiket("deposit_type", v))
        st.selectbox("Acente", ["yok"] + sec["agent"] + ["diger"], key="acente",
                     format_func=lambda v: {"yok": "Acente yok", "diger": "Diğer acente"}.get(v, f"Acente {v}"))
        st.checkbox("Şirket üzerinden yapılan rezervasyon", key="sirket")
        st.number_input("Ortalama günlük fiyat (€)", 0.0, 1000.0, step=5.0, key="fiyat")
        s1, s2 = st.columns(2)
        s1.number_input("Özel istek sayısı", 0, 5, key="ozel_istek",
                        help="Örneğin yüksek kat, çift kişilik yatak, sessiz oda")
        s2.number_input("Bekleme listesinde gün", 0, 400, key="bekleme")

    with k3:
        st.subheader("Misafir")
        st.selectbox("Ülke", sec["country"], key="ulke", format_func=lambda v: f"{etiket('country', v)} ({v})")
        st.checkbox("Daha önce bu otelde konaklamış", key="tekrar")
        st.number_input("Önceki iptal sayısı", 0, 30, key="onceki_iptal")
        st.number_input("Önceki iptal edilmemiş rezervasyon sayısı", 0, 80, key="onceki_basarili")

    gonder = st.form_submit_button("İptal olasılığını hesapla", type="primary", icon=":material/calculate:",
                                   width="stretch")

# ------------------------------------------------------------------ doğrulama ve tahmin
if gonder:
    s = st.session_state
    hatalar = []
    if s.ayrilis <= s.varis:
        hatalar.append("Çıkış tarihi giriş tarihinden sonra olmalıdır.")
    if s.varis < s.rez_tarihi:
        hatalar.append("Giriş tarihi rezervasyon tarihinden önce olamaz.")
    if s.yetiskin + s.cocuk + s.bebek == 0:
        hatalar.append("En az bir misafir olmalıdır.")
    if (s.varis - s.rez_tarihi).days > 740:
        hatalar.append("Rezervasyon en fazla ~2 yıl önceden yapılabilir (veri setindeki en uzun süre 737 gün).")

    if hatalar:
        for h in hatalar:
            st.error(h)
        st.session_state.pop("sonuc", None)
    else:
        hafta_sonu, hafta_ici = gece_sayilari(s.varis, s.ayrilis)
        acente = {"yok": np.nan, "diger": 99999.0}.get(s.acente, s.acente)
        rezervasyon = pd.DataFrame([{
            "hotel": s.otel,
            "lead_time": (s.varis - s.rez_tarihi).days,
            "arrival_date_year": s.varis.year,
            "arrival_date_month": AYLAR_EN[s.varis.month - 1],
            "arrival_date_week_number": s.varis.isocalendar().week,
            "arrival_date_day_of_month": s.varis.day,
            "stays_in_weekend_nights": hafta_sonu,
            "stays_in_week_nights": hafta_ici,
            "adults": s.yetiskin,
            "children": float(s.cocuk),
            "babies": s.bebek,
            "meal": s.yemek,
            "country": s.ulke,
            "market_segment": s.segment,
            "distribution_channel": s.kanal,
            "is_repeated_guest": int(s.tekrar),
            "previous_cancellations": s.onceki_iptal,
            "previous_bookings_not_canceled": s.onceki_basarili,
            "reserved_room_type": s.oda,
            "deposit_type": s.depozito,
            "agent": float(acente),
            "company": 1.0 if s.sirket else np.nan,
            "days_in_waiting_list": s.bekleme,
            "customer_type": s.musteri,
            "adr": float(s.fiyat),
            "total_of_special_requests": s.ozel_istek,
        }])
        olasilik = float(model.predict_proba(rezervasyon)[0, 1])
        aciklama, baslangic = tahmini_acikla(model, rezervasyon)
        st.session_state.sonuc = {
            "olasilik": olasilik,
            "aciklama": aciklama,
            "baslangic": baslangic,
            "rezervasyon": rezervasyon,
        }

# ------------------------------------------------------------------ sonuç
if "sonuc" in st.session_state:
    sonuc = st.session_state.sonuc
    olasilik = sonuc["olasilik"]
    seviye, renk = risk_seviyesi(olasilik)

    st.divider()
    st.subheader("Sonuç")
    r1, r2 = st.columns([1, 2], gap="large")

    with r1:
        st.metric("İptal olasılığı", f"%{olasilik * 100:.1f}")
        st.progress(olasilik)
        st.markdown(f"Risk seviyesi: :{renk}-badge[{seviye}]")
        if olasilik >= 0.5:
            st.write("**Model kararı:** Rezervasyonun **iptal edilmesi bekleniyor** (eşik: %50).")
        else:
            st.write("**Model kararı:** Rezervasyonun **iptal edilmemesi bekleniyor** (eşik: %50).")
        oneriler = {
            "Düşük risk": "Standart süreç yeterli.",
            "Orta risk": "Girişten önce misafire teyit/hatırlatma mesajı gönderilmesi önerilir.",
            "Yüksek risk": "Misafirle teyit iletişimi kurulması ve odanın fazla rezervasyon (overbooking) "
                           "planlamasında dikkate alınması önerilir.",
        }
        st.info(oneriler[seviye], icon=":material/lightbulb:")
        st.caption(
            "Risk seviyeleri: %30'un altı düşük, %30–50 orta, %50 ve üzeri yüksek. "
            "Test setinde model, iptallerin %78'ini yakalamış; iptal dediği rezervasyonların %65'i gerçekten "
            "iptal edilmiştir."
        )

    with r2:
        aciklama = sonuc["aciklama"].head(8)
        st.markdown("**Bu tahmine en çok etki eden faktörler**")
        grafik_verisi = aciklama.assign(
            Puan=lambda d: d["Etki"] * 100,
            Yon=lambda d: np.where(d["Etki"] > 0, "İptal olasılığını artırıyor", "İptal olasılığını azaltıyor"),
        )
        grafik = (
            alt.Chart(grafik_verisi)
            .mark_bar()
            .encode(
                x=alt.X("Puan:Q", title="İptal olasılığına katkı (yüzde puan)"),
                y=alt.Y("Özellik:N", sort=alt.EncodingSortField("Puan", op="sum", order="descending"), title=None,
                        axis=alt.Axis(labelLimit=260)),
                color=alt.Color("Yon:N", title=None, legend=None,
                                scale=alt.Scale(domain=["İptal olasılığını artırıyor", "İptal olasılığını azaltıyor"],
                                                range=["#DD8452", "#4C72B0"])),
                tooltip=[alt.Tooltip("Özellik:N"), alt.Tooltip("Puan:Q", format="+.1f", title="Katkı (puan)")],
            )
            .properties(height=34 * len(grafik_verisi) + 70)
        )
        st.altair_chart(grafik, width="stretch")
        st.caption(":orange[Turuncu]: iptal olasılığını artırıyor · :blue[Mavi]: iptal olasılığını azaltıyor")

        with st.expander("Bu açıklama nasıl hesaplanıyor?"):
            baslangic = sonuc["baslangic"]
            st.write(
                "Katkılar **SHAP** (SHapley Additive exPlanations) yöntemiyle hesaplanır. SHAP, oyun teorisindeki "
                "Shapley değerlerine dayanır: modelin **ortalama tahmininden** bu rezervasyonun tahminine kadar olan "
                "farkı, her bilginin katkısına adil şekilde paylaştırır. Bu yüzden "
                "*başlangıç değeri + tüm katkıların toplamı = tahmin edilen olasılık* olur."
            )
            st.write(
                f"Bu modelde başlangıç değeri **%{baslangic * 100:.0f}**'dir. Model sınıf ağırlıklandırma ile "
                "eğitildiği için iptal eden ve etmeyen rezervasyonlar eğitimde eşit ağırlık taşır; bu yüzden ortalama "
                f"tahmin, verideki gerçek iptal oranından (%27,5) yüksektir. Bu rezervasyon için: "
                f"%{baslangic * 100:.0f} + ({(sonuc['olasilik'] - baslangic) * 100:+.1f} puan) = "
                f"%{sonuc['olasilik'] * 100:.1f}."
            )
            st.write(
                "One-hot kodlanmış sütunların (örneğin her ülke için ayrı bir sütun) ve birbirine bağlı sütunların "
                "(pazar segmenti, dağıtım kanalı ve acente gibi) katkıları tek bir başlık altında toplanmıştır. "
                "Grafikte en büyük 8 katkı gösterilir."
            )

    with st.expander("Modele gönderilen veriler"):
        st.dataframe(sonuc["rezervasyon"].T.rename(columns={0: "değer"}).astype(str), width="stretch")
