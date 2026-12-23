# Otel Rezervasyonu İptal Tahmini

Bir otel rezervasyonunun ileride iptal edilip edilmeyeceğini, **rezervasyon yapıldığı anda bilinen bilgilere göre** tahmin eden makine öğrenmesi projesi. Eğitilen model, Streamlit ile geliştirilmiş bir web uygulamasında kullanılmaktadır.

- **Veri seti:** [Hotel booking demand — Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Antonio, Almeida & Nunes, 2019, *Data in Brief*; lisans: CC BY 4.0)
- **Kapsam:** Portekiz'deki bir şehir oteli ve bir tatil oteline ait 119.390 rezervasyon (Temmuz 2015 – Ağustos 2017)
- **Problem türü:** Denetimli öğrenme, ikili sınıflandırma (hedef: `is_canceled`)
- **Tematik alan:** Turizm

## Problem tanımı

Otel rezervasyonlarının önemli bir kısmı iptal edilir ve son anda yapılan iptaller boş odalara, dolayısıyla gelir kaybına yol açar. Bir rezervasyonun iptal olasılığını önceden bilen bir otel; teyit iletişimi, depozito politikası ve fazla rezervasyon (*overbooking*) planlaması gibi önlemleri buna göre alabilir.

## Sonuçlar

Altı algoritma eğitim setinde 5-katlı çapraz doğrulama ile karşılaştırıldı ve hiperparametreleri optimize edildi. Sonuçlar, modellerin eğitimde görmediği 17.445 rezervasyonluk test seti üzerindedir.

| Model | CV F1 (varsayılan → optimize) | Test F1 | Test ROC-AUC | Test Accuracy |
|---|---|---|---|---|
| **Random Forest (final model)** | 0,693 → **0,701** | **0,710** | **0,898** | **0,825** |
| XGBoost | 0,686 → 0,699 | 0,703 | 0,897 | 0,815 |
| Karar Ağacı | 0,588 → 0,652 | 0,662 | 0,867 | 0,771 |
| SVM (20.000 satırlık örneklem) | 0,650 → 0,654 | 0,658 | 0,862 | 0,768 |
| Lojistik Regresyon | 0,621 → 0,622 | 0,627 | 0,832 | 0,749 |
| KNN | 0,576 → 0,594 | 0,599 | 0,834 | 0,804 |
| Temel model (her zaman "iptal yok") | — | 0,000 | 0,500 | 0,725 |

Final model, test setindeki iptallerin **%78'ini** yakalamakta (recall); "iptal" olarak işaretlediği rezervasyonların **%65'i** gerçekten iptal edilmektedir (precision).

## Proje yapısı

```
data/
  hotel_bookings.csv        Kaggle veri seti
notebooks/
  01_eda.ipynb              Keşifsel veri analizi ve ön işleme kararları
  02_modelleme.ipynb        Model eğitimi, hiperparametre optimizasyonu, değerlendirme
src/
  preprocess.py             Veri temizleme ve ön işleme pipeline'ı (notebook ve uygulama ortak kullanır)
models/
  final_model.joblib        Eğitilmiş final pipeline (ön işleme + Random Forest)
  model_sonuclari.json      Tüm modellerin test metrikleri, hiperparametreleri, ROC eğrileri
app/
  app.py                    Streamlit uygulamasının giriş noktası
  yardimci.py               Model/veri yükleme ve tahmin açıklaması
  sayfalar/                 Uygulama sayfaları
report/
  rapor.md                  Proje raporu (Markdown)
  rapor.pdf                 Proje raporu (PDF)
  pdf_olustur.py            rapor.md dosyasından PDF üretir: python report/pdf_olustur.py
  sekiller/                 Rapordaki şekiller
```

## Kurulum

Python 3.14 ile test edilmiştir.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Web uygulamasını çalıştırma

Proje kök klasöründen:

```bash
streamlit run app/app.py
```

Uygulama tarayıcıda `http://localhost:8501` adresinde açılır ve üç sayfadan oluşur:

1. **İptal Tahmini:** Rezervasyon bilgileri (otel, tarihler, misafir sayısı, pazar segmenti, depozito türü, ülke, misafir geçmişi vb.) girilir. Uygulama iptal olasılığını, risk seviyesini (düşük / orta / yüksek), önerilen aksiyonu ve tahmine en çok etki eden faktörleri (SHAP değerleri) gösterir. Hazır yüksek/düşük riskli örnekler bulunur.
2. **Model Karşılaştırma:** Altı modelin test metrikleri, hiperparametre optimizasyonunun etkisi, ROC eğrileri, karışıklık matrisleri, özellik önemleri ve seçilen hiperparametreler.
3. **Veri Analizi:** İptal oranının rezervasyon özelliklerine göre dağılımı (otel türüne göre filtrelenebilir) ve veri hazırlama özeti.

## Yöntem

### Veri hazırlama (`01_eda.ipynb`, `src/preprocess.py`)
- **Tekrar eden satırlar:** 31.994 birebir tekrar eden satır silindi (eğitim ve test setleri arasında aynı satırın bulunmasını önlemek için). Temizlik sonrası 87.223 satır, iptal oranı %27,5.
- **Veri sızıntısı:** Rezervasyon anında bilinmeyen sütunlar modelden çıkarıldı: `reservation_status`, `reservation_status_date`, `assigned_room_type`, `booking_changes`, `required_car_parking_spaces`.
- **Hatalı kayıtlar:** Misafir sayısı 0 olan rezervasyonlar, negatif ve aşırı fiyatlar, tanımsız segment/kanal kayıtları silindi.
- **Eksik değerler:** `country` → "Unknown", `children` → 0, `agent` → "none" + `has_agent`; `company` (%94 eksik) yerine `has_company`.
- **Özellik mühendisliği:** `total_nights`, `total_guests`, `has_children`, varış ayı (1–12).
- **Kodlama ve ölçekleme:** Kategorik sütunlara one-hot encoding (nadir kategoriler, örneğin küçük ülkeler, tek bir "diğer" kategorisinde birleştirilir), sayısal sütunlara StandardScaler. Tüm adımlar bir scikit-learn `Pipeline` içinde, sadece eğitim verisiyle fit edilir.

### Modelleme (`02_modelleme.ipynb`)
- **Veri bölme:** %80 eğitim / %20 test, tabakalı (stratified).
- **Algoritmalar:** Lojistik Regresyon, KNN, Karar Ağacı, Random Forest, XGBoost, SVM.
- **Sınıf dengesizliği:** Sınıf ağırlıklandırma (`class_weight="balanced"`, XGBoost'ta `scale_pos_weight`); SMOTE ile karşılaştırıldı.
- **Hiperparametre optimizasyonu:** GridSearchCV (LR, KNN, Karar Ağacı, SVM) ve RandomizedSearchCV (Random Forest, XGBoost), 5-katlı tabakalı çapraz doğrulama, F1 skoruna göre.
- **Değerlendirme:** Accuracy, precision, recall, F1, ROC-AUC, karışıklık matrisi, ROC eğrileri; aşırı öğrenme analizi, özellik önemi, karar eşiği analizi, veri sızıntısı deneyi ve zamana göre doğrulama.

### Sınırlılıklar
- Zamana göre doğrulamada (2015–2016 ile eğitim, 2017 ile test) performans düşmektedir (F1 0,710 → 0,598), çünkü iptal oranı yıllar içinde artmıştır (%20 → %32). Gerçek kullanımda modelin düzenli olarak güncel verilerle yeniden eğitilmesi gerekir.
- Veri yalnızca iki otele ve 2015–2017 dönemine aittir; başka otellere genellenebilirliği bilinmemektedir.
