"""Web uygulamasının ortak yardımcıları: model/veri yükleme, etiketler, tahmin açıklaması."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

KOK = Path(__file__).resolve().parent.parent
if str(KOK) not in sys.path:
    sys.path.insert(0, str(KOK))

from src.preprocess import CATEGORICAL_FEATURES, TARGET, clean_rows, load_raw  # noqa: E402

MODEL_YOLU = KOK / "models" / "final_model.joblib"
SONUC_YOLU = KOK / "models" / "model_sonuclari.json"
VERI_YOLU = KOK / "data" / "hotel_bookings.csv"

AYLAR_EN = ["January", "February", "March", "April", "May", "June", "July", "August",
            "September", "October", "November", "December"]
AYLAR_TR = ["Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran", "Temmuz", "Ağustos",
            "Eylül", "Ekim", "Kasım", "Aralık"]

# Kodların Türkçe karşılıkları (veri setindeki değer → arayüzde gösterilen etiket)
ETIKETLER = {
    "hotel": {"City Hotel": "Şehir oteli", "Resort Hotel": "Tatil oteli"},
    "meal": {"BB": "Oda + kahvaltı (BB)", "HB": "Yarım pansiyon (HB)", "FB": "Tam pansiyon (FB)",
             "SC": "Yemeksiz (SC)"},
    "market_segment": {"Online TA": "Online seyahat acentesi", "Offline TA/TO": "Seyahat acentesi / tur operatörü",
                       "Direct": "Doğrudan", "Groups": "Grup", "Corporate": "Kurumsal",
                       "Complementary": "Ücretsiz konaklama", "Aviation": "Havacılık"},
    "distribution_channel": {"TA/TO": "Seyahat acentesi / tur operatörü", "Direct": "Doğrudan",
                             "Corporate": "Kurumsal", "GDS": "Küresel dağıtım sistemi (GDS)"},
    "customer_type": {"Transient": "Bireysel (kısa süreli)", "Transient-Party": "Bireysel grup",
                      "Contract": "Sözleşmeli", "Group": "Grup"},
    "deposit_type": {"No Deposit": "Depozito yok", "Non Refund": "İade edilmez depozito",
                     "Refundable": "İade edilebilir depozito"},
}

ULKELER = {
    "PRT": "Portekiz", "GBR": "Birleşik Krallık", "FRA": "Fransa", "ESP": "İspanya", "DEU": "Almanya",
    "ITA": "İtalya", "IRL": "İrlanda", "BEL": "Belçika", "BRA": "Brezilya", "NLD": "Hollanda",
    "USA": "ABD", "CHE": "İsviçre", "AUT": "Avusturya", "SWE": "İsveç", "CHN": "Çin", "POL": "Polonya",
    "RUS": "Rusya", "NOR": "Norveç", "ROU": "Romanya", "FIN": "Finlandiya", "ISR": "İsrail",
    "DNK": "Danimarka", "AUS": "Avustralya", "AGO": "Angola", "TUR": "Türkiye", "JPN": "Japonya",
    "LUX": "Lüksemburg", "GRC": "Yunanistan", "CZE": "Çekya", "HUN": "Macaristan", "IND": "Hindistan",
    "MAR": "Fas", "ARG": "Arjantin", "CAN": "Kanada", "KOR": "Güney Kore", "MEX": "Meksika",
    "Unknown": "Bilinmiyor",
}

# Tahmin açıklamasında model sütunlarının gruplandığı başlıklar. One-hot kodlanmış sütunlar
# (örneğin country_PRT, country_GBR) ve birbirine bağlı sütunlar tek bir başlık altında toplanır.
ACIKLAMA_GRUPLARI = {
    "lead_time": "Rezervasyon ile varış arası süre",
    "country": "Ülke",
    "deposit_type": "Depozito türü",
    "market_segment": "Rezervasyon kanalı (segment, kanal, acente)",
    "distribution_channel": "Rezervasyon kanalı (segment, kanal, acente)",
    "agent": "Rezervasyon kanalı (segment, kanal, acente)",
    "has_agent": "Rezervasyon kanalı (segment, kanal, acente)",
    "has_company": "Rezervasyon kanalı (segment, kanal, acente)",
    "customer_type": "Müşteri tipi",
    "hotel": "Otel türü",
    "adr": "Günlük fiyat",
    "total_of_special_requests": "Özel istek sayısı",
    "previous_cancellations": "Önceki iptaller",
    "is_repeated_guest": "Misafirin önceki konaklamaları",
    "previous_bookings_not_canceled": "Misafirin önceki konaklamaları",
    "stays_in_weekend_nights": "Konaklama süresi",
    "stays_in_week_nights": "Konaklama süresi",
    "total_nights": "Konaklama süresi",
    "arrival_month": "Giriş tarihi (ay ve gün)",
    "arrival_date_day_of_month": "Giriş tarihi (ay ve gün)",
    "adults": "Misafir sayısı",
    "children": "Misafir sayısı",
    "babies": "Misafir sayısı",
    "total_guests": "Misafir sayısı",
    "has_children": "Misafir sayısı",
    "meal": "Yemek paketi",
    "reserved_room_type": "Oda tipi",
    "days_in_waiting_list": "Bekleme listesinde geçen süre",
}

RISK_SEVIYELERI = [
    (0.30, "Düşük risk", "green"),
    (0.50, "Orta risk", "orange"),
    (1.01, "Yüksek risk", "red"),
]


def etiket(sutun, deger):
    """Bir kodun Türkçe etiketini döndürür (yoksa kodun kendisini)."""
    if sutun == "country":
        return ULKELER.get(deger, deger)
    return ETIKETLER.get(sutun, {}).get(deger, deger)


def sayi(n):
    """Tam sayıyı Türkçe biçimde (binlik ayırıcı nokta) yazar: 17445 → '17.445'."""
    return f"{int(n):,}".replace(",", ".")


def risk_seviyesi(olasilik):
    for sinir, ad, renk in RISK_SEVIYELERI:
        if olasilik < sinir:
            return ad, renk
    return RISK_SEVIYELERI[-1][1:]


@st.cache_resource(show_spinner="Model yükleniyor...")
def model_yukle():
    return joblib.load(MODEL_YOLU)


@st.cache_data
def sonuclari_yukle():
    with open(SONUC_YOLU, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner="Veri yükleniyor...")
def veri_yukle():
    """Model eğitiminde kullanılan temizlenmiş veri."""
    return clean_rows(load_raw(VERI_YOLU))


@st.cache_data
def secenekler():
    """Form seçenekleri: kategoriler sıklık sırasına göre."""
    df = veri_yukle()
    sirali = lambda s: s.value_counts().index.tolist()
    return {
        "country": sirali(df["country"].dropna()),
        "agent": [int(a) for a in df["agent"].dropna().value_counts().head(15).index],
        "reserved_room_type": sorted(df["reserved_room_type"].unique()),
        "market_segment": sirali(df["market_segment"]),
        "distribution_channel": sirali(df["distribution_channel"]),
        "customer_type": sirali(df["customer_type"]),
        "deposit_type": sirali(df["deposit_type"]),
        "meal": sirali(df["meal"]),
    }


@st.cache_resource
def aciklayici_yukle():
    """Random Forest için SHAP TreeExplainer."""
    return shap.TreeExplainer(model_yukle().named_steps["model"])


def _orijinal_sutun(ozellik_adi):
    """Dönüştürülmüş özellik adından (örn. 'kategorik__country_PRT') orijinal sütun adını bulur."""
    ad = ozellik_adi.split("__", 1)[1]
    for sutun in CATEGORICAL_FEATURES:
        if ad.startswith(sutun + "_"):
            return sutun
    return ad


def tahmini_acikla(model, rezervasyon):
    """SHAP değerleriyle her özellik grubunun iptal olasılığına katkısını hesaplar.

    SHAP, modelin ortalama tahmininden (başlangıç değeri) bu rezervasyonun tahminine kadar olan farkı
    özellikler arasında paylaştırır: başlangıç değeri + tüm katkıların toplamı = tahmin.
    Pozitif katkı: bu bilgi iptal olasılığını artırıyor; negatif katkı: azaltıyor.
    Döndürür: (katkı tablosu, başlangıç değeri)
    """
    on_isleme = model[:-1]
    donusmus = on_isleme.transform(rezervasyon)
    aciklayici = aciklayici_yukle()
    degerler = np.asarray(aciklayici.shap_values(donusmus, check_additivity=False))
    iptal_katkilari = degerler[0, :, 1] if degerler.ndim == 3 else degerler[1][0]
    baslangic = float(np.ravel(aciklayici.expected_value)[1])

    adlar = on_isleme.named_steps["onisleme"].get_feature_names_out()
    gruplar = [ACIKLAMA_GRUPLARI.get(_orijinal_sutun(a), "Diğer") for a in adlar]
    tablo = (
        pd.DataFrame({"Özellik": gruplar, "Etki": iptal_katkilari})
        .groupby("Özellik", as_index=False)["Etki"].sum()
        .sort_values("Etki", key=np.abs, ascending=False)
    )
    return tablo, baslangic
