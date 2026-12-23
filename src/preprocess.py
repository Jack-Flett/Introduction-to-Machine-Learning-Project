"""Otel rezervasyonu iptal tahmini: veri temizleme ve ön işleme adımları.

Bu modül hem modelleme notebook'u (`notebooks/02_modelleme.ipynb`) hem de web
uygulaması tarafından kullanılır. Böylece eğitimde ve tahminde birebir aynı
dönüşümler uygulanır.

İki tür adım var:
1. `clean_rows`: Sadece eğitim verisine uygulanan, satır silen temizlik adımları
   (tekrarlar, hatalı kayıtlar). Kurallar sabittir, veriden öğrenilmez.
2. `build_pipeline`: Özellik üretimi + kodlama + ölçeklendirme + model. Pipeline
   sadece eğitim verisiyle fit edilir ve tek bir rezervasyon için de çalışır.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

TARGET = "is_canceled"

# Rezervasyon anında bilinmeyen (sızıntılı) sütunlar — bkz. 01_eda.ipynb, Bölüm 5
LEAKY_COLUMNS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "booking_changes",
    "required_car_parking_spaces",
]

MONTHS = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
}

NUMERIC_FEATURES = [
    "lead_time",
    "arrival_month",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "days_in_waiting_list",
    "adr",
    "total_of_special_requests",
    # Üretilen özellikler
    "total_nights",
    "total_guests",
    "has_children",
    "has_agent",
    "has_company",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "meal",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "country",
    "agent",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Bir kategorik sütunda tutulacak en fazla kategori sayısı. Daha nadir olanlar
# tek bir "infrequent" (Diğer) kategorisinde birleşir. country ve agent için etkili.
MAX_CATEGORIES = 16


def load_raw(path):
    """Ham CSV dosyasını okur."""
    return pd.read_csv(path)


def clean_rows(df):
    """Eğitim verisini temizler (01_eda.ipynb, Bölüm 4 ve 11'deki kararlar).

    - Birebir tekrar eden satırları siler.
    - Misafir sayısı 0 olan rezervasyonları siler.
    - Negatif ve aşırı (> 1000) günlük fiyatları siler.
    - "Undefined" market segmenti / dağıtım kanalı olan satırları siler.
    - meal = "Undefined" değerini "SC" (yemeksiz) ile birleştirir.
    """
    df = df.drop_duplicates()
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[guests > 0]
    df = df[(df["adr"] >= 0) & (df["adr"] <= 1000)]
    df = df[(df["market_segment"] != "Undefined") & (df["distribution_channel"] != "Undefined")]
    df = df.assign(meal=df["meal"].replace("Undefined", "SC"))
    return df.reset_index(drop=True)


def add_features(X, extra_numeric=()):
    """Eksik değerleri doldurur, yeni özellikler üretir ve model sütunlarını döndürür.

    Pipeline'ın ilk adımıdır. Kurallar sabit olduğu için (veriden öğrenilen bir
    değer yok) tek bir rezervasyona da uygulanabilir.

    `extra_numeric`: Deney amaçlı modele eklenecek ek sayısal sütunlar (örneğin
    sızıntı deneyinde `required_car_parking_spaces`). Normal kullanımda boştur.
    """
    X = X.copy()

    # Eksik değerler
    X["children"] = X["children"].fillna(0)
    X["country"] = X["country"].fillna("Unknown")
    X["has_agent"] = X["agent"].notna().astype(int)
    X["agent"] = X["agent"].map(lambda v: "none" if pd.isna(v) else str(int(v)))
    X["has_company"] = X["company"].notna().astype(int)

    # Yeni özellikler
    X["arrival_month"] = X["arrival_date_month"].map(MONTHS)
    X["total_nights"] = X["stays_in_weekend_nights"] + X["stays_in_week_nights"]
    X["total_guests"] = X["adults"] + X["children"] + X["babies"]
    X["has_children"] = ((X["children"] + X["babies"]) > 0).astype(int)

    return X[FEATURES + list(extra_numeric)]


def build_preprocessor(extra_numeric=()):
    """Sayısal sütunları ölçekler, kategorik sütunları one-hot kodlar."""
    return ColumnTransformer(
        transformers=[
            ("sayisal", StandardScaler(), NUMERIC_FEATURES + list(extra_numeric)),
            (
                "kategorik",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=MAX_CATEGORIES,
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def build_pipeline(model, extra_numeric=()):
    """Özellik üretimi + ön işleme + model adımlarından oluşan tam pipeline."""
    extra_numeric = tuple(extra_numeric)
    return Pipeline(
        steps=[
            ("ozellik", FunctionTransformer(add_features, kw_args={"extra_numeric": extra_numeric})),
            ("onisleme", build_preprocessor(extra_numeric)),
            ("model", model),
        ]
    )
