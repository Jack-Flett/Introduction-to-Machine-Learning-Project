"""Veri Analizi sayfası: temizlenmiş veride iptal oranının değişkenlere göre dağılımı."""

import altair as alt
import pandas as pd
import streamlit as st

from yardimci import AYLAR_EN, AYLAR_TR, TARGET, etiket, sayi, veri_yukle

df_tum = veri_yukle()

st.title("Veri Analizi")
st.write(
    "Modelin eğitildiği veride iptal oranının rezervasyon özelliklerine göre nasıl değiştiği. "
    "Veri, Portekiz'deki bir şehir oteli ve bir tatil oteline ait 2015–2017 rezervasyonlarından oluşuyor."
)

otel = st.segmented_control("Otel", ["Tümü", "City Hotel", "Resort Hotel"], default="Tümü",
                            format_func=lambda v: v if v == "Tümü" else etiket("hotel", v))
df = df_tum if otel in (None, "Tümü") else df_tum[df_tum["hotel"] == otel]
GENEL = df[TARGET].mean()

k = st.columns(4)
k[0].metric("Rezervasyon sayısı", sayi(len(df)))
k[1].metric("İptal oranı", f"%{GENEL * 100:.1f}")
k[2].metric("Ortalama günlük fiyat", f"{df['adr'].mean():.0f} €")
k[3].metric("Farklı ülke", sayi(df["country"].nunique()))


def oran_grafigi(veri, sutun, baslik, sira=None, etiketle=True):
    """Her kategori için iptal oranı (yatay çubuk) ve genel iptal oranı (kesikli çizgi)."""
    ozet = veri.groupby(sutun, observed=True)[TARGET].agg(oran="mean", adet="size").reset_index()
    ozet["Kategori"] = ozet[sutun].map(lambda v: etiket(sutun, v)) if etiketle else ozet[sutun].astype(str)
    sira_listesi = ([etiket(sutun, v) if etiketle else str(v) for v in sira] if sira is not None
                    else ozet.sort_values("oran", ascending=False)["Kategori"].tolist())
    cubuk = alt.Chart(ozet).mark_bar(color="#DD8452").encode(
        y=alt.Y("Kategori:N", sort=sira_listesi, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("oran:Q", title="İptal oranı", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        tooltip=[alt.Tooltip("Kategori:N"), alt.Tooltip("oran:Q", format=".1%", title="İptal oranı"),
                 alt.Tooltip("adet:Q", title="Rezervasyon sayısı")],
    )
    cizgi = alt.Chart(pd.DataFrame({"x": [GENEL]})).mark_rule(strokeDash=[5, 5], color="gray").encode(x="x:Q")
    st.markdown(f"**{baslik}**")
    st.altair_chart((cubuk + cizgi).properties(height=max(30 * len(ozet) + 80, 170)), width="stretch")


st.caption("Kesikli çizgi: seçili verideki genel iptal oranı. Çubukların üzerine gelince rezervasyon sayısı görünür.")

# ------------------------------------------------------------------ rezervasyon zamanlaması
g1, g2 = st.columns(2, gap="large")
with g1:
    araliklar = ["0-7 gün", "8-30 gün", "31-90 gün", "91-180 gün", "181-365 gün", "365+ gün"]
    lead = df.assign(lead_araligi=pd.cut(df["lead_time"], [-1, 7, 30, 90, 180, 365, 800], labels=araliklar))
    oran_grafigi(lead, "lead_araligi", "Rezervasyonun ne kadar önceden yapıldığına göre", sira=araliklar,
                 etiketle=False)
with g2:
    ay = df.assign(ay=df["arrival_date_month"].map(dict(zip(AYLAR_EN, AYLAR_TR))))
    oran_grafigi(ay, "ay", "Giriş ayına göre", sira=AYLAR_TR, etiketle=False)

# ------------------------------------------------------------------ rezervasyon türü
g3, g4 = st.columns(2, gap="large")
with g3:
    oran_grafigi(df, "market_segment", "Pazar segmentine göre")
with g4:
    oran_grafigi(df, "deposit_type", "Depozito türüne göre")
    st.caption(
        "İade edilmez depozitolu rezervasyonların iptal oranı beklenmedik şekilde yüksek. Bu rezervasyonlar "
        "verinin yalnızca ~%1'ini oluşturuyor ve çoğu grup / tur operatörü rezervasyonu."
    )

# ------------------------------------------------------------------ misafir
g5, g6 = st.columns(2, gap="large")
with g5:
    ulke_sirasi = df["country"].value_counts().head(15).index.tolist()
    oran_grafigi(df[df["country"].isin(ulke_sirasi)], "country", "En sık 15 ülke (rezervasyon sayısı sırasıyla)",
                 sira=ulke_sirasi)
with g6:
    istek = df.assign(ozel_istek=df["total_of_special_requests"].clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"}))
    oran_grafigi(istek, "ozel_istek", "Özel istek sayısına göre", sira=["0", "1", "2", "3+"], etiketle=False)

g7, g8 = st.columns(2, gap="large")
with g7:
    gecmis = df.assign(gecmis=(df["previous_cancellations"] > 0).map({False: "Önceki iptali yok",
                                                                       True: "Önceki iptali var"}))
    oran_grafigi(gecmis, "gecmis", "Misafirin iptal geçmişine göre", sira=["Önceki iptali yok", "Önceki iptali var"],
                 etiketle=False)
with g8:
    oran_grafigi(df, "customer_type", "Müşteri tipine göre")

# ------------------------------------------------------------------ veri hazırlama
st.divider()
st.subheader("Veri hazırlama özeti")
st.markdown(
    """
- **Tekrar eden satırlar:** Ham verideki 119.390 satırın 31.994'ü birebir tekrar ettiği için silindi.
- **Hatalı kayıtlar:** Misafir sayısı 0 olan rezervasyonlar, negatif ve aşırı (> 1000 €) fiyatlar ile tanımsız segment/kanal kayıtları silindi.
- **Veri sızıntısı:** Rezervasyon anında bilinmeyen sütunlar modelden çıkarıldı: rezervasyonun son durumu (`reservation_status`) ve tarihi, otele gelişte verilen oda tipi (`assigned_room_type`), sonradan yapılan değişiklik sayısı (`booking_changes`) ve otopark talebi (`required_car_parking_spaces`, talep eden 7.313 rezervasyonun hiçbiri iptal edilmemiş).
- **Eksik değerler:** Ülke → "Unknown", çocuk sayısı → 0, acente → "yok"; şirket bilgisi (%94 eksik) yerine "şirket üzerinden mi?" özelliği.
- **Yıl bilgisi** modelde kullanılmadı, çünkü model gelecekteki yıllar için tahmin yapacak.

Ayrıntılı analiz: `notebooks/01_eda.ipynb`
"""
)
