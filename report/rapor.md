# Otel Rezervasyonu İptal Tahmini

**Makine Öğrenmesi Dönem Projesi Raporu**

| | |
|---|---|
| **Hazırlayan** | Jack Emre Flett — 1306230011 |
| **Ders** | Introduction to Machine Learning |
| **Tarih** | 23/12/2026 |
| **Veri seti** | [Hotel booking demand — Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| **Kaynak kod** | https://github.com/Jack-Flett/Introduction-to-Machine-Learning-Project |

## Özet

Bu projede, bir otel rezervasyonunun ileride iptal edilip edilmeyeceğini **rezervasyon yapıldığı anda bilinen bilgilere göre** tahmin eden bir sınıflandırma modeli geliştirilmiş ve bu model bir web uygulamasına dönüştürülmüştür. Portekiz'deki iki otele ait 119.390 rezervasyondan oluşan Kaggle veri seti üzerinde keşifsel veri analizi yapılmış; tekrar eden kayıtlar, hatalı değerler ve **veri sızıntısı** yaratan sütunlar tespit edilerek temizlenmiştir. Lojistik Regresyon, K-En Yakın Komşu, Karar Ağacı, Random Forest, XGBoost ve Destek Vektör Makinesi olmak üzere altı algoritma, 5-katlı çapraz doğrulama ile karşılaştırılmış ve hiperparametreleri grid search / random search ile optimize edilmiştir. En iyi model olan **Random Forest**, test setinde **F1 = 0,710**, **ROC-AUC = 0,898** ve **doğruluk = 0,825** değerlerine ulaşmış; iptallerin %78'ini yakalamıştır. Model, iptal olasılığını, risk seviyesini ve tahmine etki eden faktörleri (SHAP) gösteren bir Streamlit web uygulamasına entegre edilmiştir.

## 1. Giriş ve Problem Tanımı

Otelcilik sektöründe rezervasyon iptalleri önemli bir gelir kaybı kaynağıdır. Son anda iptal edilen bir oda genellikle yeniden satılamaz ve boş kalır. Oteller bu riske karşı fazla rezervasyon (*overbooking*), depozito ve iptal politikaları gibi önlemler uygular; ancak bu önlemlerin tüm rezervasyonlara aynı şekilde uygulanması hem misafir memnuniyetini düşürür hem de verimsizdir.

Bu projenin amacı, bir rezervasyonun **iptal edilme olasılığını rezervasyon anında tahmin etmek** ve otelin önlemlerini yüksek riskli rezervasyonlara yönlendirebilmesini sağlamaktır.

- **Öğrenme türü:** Denetimli öğrenme. Her geçmiş rezervasyon için sonucun (iptal edildi / edilmedi) bilindiği etiketli veri kullanılmıştır.
- **Problem türü:** İkili sınıflandırma. Hedef değişken `is_canceled` 0 (iptal edilmedi) veya 1 (iptal edildi) değerini alır.
- **Temel kısıt:** Model yalnızca rezervasyon anında bilinen bilgileri kullanmalıdır. Sonradan oluşan bilgiler (misafirin otele gelip gelmediği, sonradan yapılan değişiklikler vb.) modele verilmemelidir.
- **Başarı ölçütü:** Sınıflar dengesiz olduğu için (her 4 rezervasyondan yaklaşık 1'i iptal) doğruluk yerine **F1 skoru** ana ölçüt, **ROC-AUC** ikincil ölçüt olarak seçilmiştir.

## 2. Veri Seti

| Özellik | Değer |
|---|---|
| Kaynak | Kaggle — *Hotel booking demand* (J. Mostipak); orijinal çalışma: Antonio, Almeida ve Nunes (2019), *Data in Brief* |
| Lisans | CC BY 4.0 |
| Kapsam | Portekiz'de bir şehir oteli (*City Hotel*) ve bir tatil oteli (*Resort Hotel*), Temmuz 2015 – Ağustos 2017 varışlı rezervasyonlar |
| Boyut | 119.390 satır, 32 sütun |
| Hedef değişken | `is_canceled` (ham veride %37 iptal) |

Sütunlar; otel türü, rezervasyon ile varış arasındaki gün sayısı (`lead_time`), varış tarihi, konaklama gece sayıları, misafir sayıları, yemek paketi, ülke, pazar segmenti, dağıtım kanalı, misafir geçmişi (önceki iptaller, önceki konaklamalar), oda tipi, depozito türü, acente/şirket, müşteri tipi, ortalama günlük fiyat (`adr`), özel istek sayısı ve rezervasyonun son durumu gibi bilgileri içerir.

**Veri setinin seçilme nedenleri:**

1. Gerçek otellerden alınmış, yayımlanmış bir akademik çalışmaya dayanan bir veri setidir.
2. Sayısal ve kategorik değişkenleri, eksik değerleri, tekrar eden kayıtları, aykırı değerleri ve sızıntılı sütunları bir arada içerdiği için kapsamlı bir veri ön işleme çalışması gerektirir.
3. Problem, modellerin performansının belirgin şekilde ayrıştığı, ne çok kolay ne de çok zor bir problemdir; bu da model karşılaştırmasını ve hiperparametre optimizasyonunu anlamlı kılar.
4. Girdileri bir otel çalışanının rezervasyon sırasında bildiği bilgiler olduğu için web uygulamasına doğal şekilde dönüştürülebilir.

## 3. Keşifsel Veri Analizi

Keşifsel veri analizinin tamamı `notebooks/01_eda.ipynb` dosyasındadır. Bu bölümde ön işleme kararlarını yönlendiren temel bulgular özetlenmiştir.

### 3.1 Hedef değişken ve tekrar eden kayıtlar

Ham veride rezervasyonların %37'si iptal edilmiştir. Ancak verinin **%26,8'i (31.994 satır)** başka bir satırın birebir kopyasıdır ve bu kopyalar eşit dağılmamıştır: iade edilmez (*Non Refund*) depozitolu rezervasyonların **%93'ü** kopyadır. Bunların büyük olasılıkla tek tek girilmiş grup rezervasyonları olduğu değerlendirilmiştir. Tekrarlar silindikten sonra iptal oranı **%27,5'e** düşmektedir.

![Şekil 1: Ham veride hedef değişkenin dağılımı](sekiller/eda_hedef.png)

### 3.2 İptal ile ilişkili değişkenler

- **Rezervasyonun ne kadar önceden yapıldığı (`lead_time`)** en güçlü sayısal sinyaldir. Son bir hafta içinde yapılan rezervasyonların %8'i, bir yıldan daha önce yapılanların ise %41'i iptal edilmektedir. İptal edilen rezervasyonların medyan `lead_time` değeri 80 gün, edilmeyenlerinki 38 gündür (Şekil 2).
- **Misafir geçmişi:** Daha önce iptal etmiş misafirlerin iptal oranı %68, tekrar gelen misafirlerinki ise %7,6'dır. Özel istek sayısı arttıkça iptal oranı azalmaktadır (0 istek: %33, 3+ istek: %16).
- **Rezervasyon türü:** Online seyahat acentesi rezervasyonları %35, kurumsal ve doğrudan rezervasyonlar %12–15 oranında iptal edilmektedir. Şehir otelinde iptal oranı (%30) tatil otelinden (%23,5) yüksektir (Şekil 3).
- **Beklenmedik bulgu:** İade edilmez depozitolu rezervasyonların %94,7'si iptal edilmiştir. Bu rezervasyonlar tekrarlar silindikten sonra verinin yalnızca %1,2'sini (1.038 rezervasyon) oluşturmakta ve çoğunlukla grup ve tur operatörü rezervasyonlarından oluşmaktadır.
- **Zaman:** İptal oranı yaz aylarında (%30–32) kış aylarından (%21–22) yüksektir ve yıllar içinde artmıştır (2015: %20, 2016: %26, 2017: %32).
- **Ülke:** 177 farklı ülke vardır ve bunların 83'ünde 10'dan az rezervasyon bulunmaktadır. En sık 15 ülke verinin %89'unu oluşturur. Portekizli misafirlerin iptal oranı (%36), İngiltere, Fransa ve Almanya'dan gelenlerin (~%19–20) neredeyse iki katıdır.

![Şekil 2: lead_time dağılımı ve lead_time aralığına göre iptal oranı](sekiller/eda_lead_time.png)

![Şekil 3: Kategorik değişkenlere göre iptal oranları (kesikli çizgi: genel iptal oranı)](sekiller/eda_kategorik.png)

### 3.3 Veri sızıntısı

Veri sızıntısı (*data leakage*), modelin eğitimde tahmin anında mevcut olmayacak bir bilgiyi kullanmasıdır. Sızıntılı bir model test setinde çok yüksek başarı gösterir, ancak gerçek kullanımda işe yaramaz. Her sütun için "bu bilgi rezervasyon anında biliniyor mu?" sorusu sorulmuş ve aşağıdaki sütunlar tespit edilmiştir:

| Sütun | Bulgu | Neden sızıntılı? |
|---|---|---|
| `reservation_status`, `reservation_status_date` | "Canceled"/"No-Show" olanların tamamı iptal, "Check-Out" olanların tamamı iptal değil | Hedefin kendisini içerir |
| `assigned_room_type` | Gelen misafirlerin %19,7'sine, iptal edenlerin %2,6'sına farklı oda verilmiş | Oda ataması otele gelişte yapılır |
| `booking_changes` | Değişiklik yapılan rezervasyonlarda iptal oranı yarı yarıya düşük | Değişiklikler rezervasyondan sonra yapılır |
| `required_car_parking_spaces` | Otopark isteyen 7.313 rezervasyonun **hiçbiri** iptal edilmemiş | Büyük olasılıkla otele gelişte kaydedilir |

![Şekil 4: booking_changes ve otopark talebine göre iptal oranı](sekiller/eda_sizinti.png)

### 3.4 Korelasyon

Hedefle en güçlü doğrusal ilişkiler `lead_time` (+0,19), `required_car_parking_spaces` (−0,18), `adr` (+0,13) ve özel istek sayısıdır (−0,12). Sayısal değişkenler arasında çok yüksek korelasyon yoktur. Korelasyon değerlerinin genel olarak düşük olması değişkenlerin işe yaramadığı anlamına gelmez: Pearson korelasyonu yalnızca doğrusal ilişkiyi ölçer ve en güçlü sinyallerin bir kısmı kategorik değişkenlerdedir.

![Şekil 5: Sayısal değişkenlerin korelasyon matrisi ve hedefle korelasyonları](sekiller/eda_korelasyon.png)

## 4. Veri Ön İşleme

Ön işleme adımları `src/preprocess.py` dosyasında tanımlanmıştır ve hem modelleme notebook'u hem de web uygulaması tarafından kullanılır.

### 4.1 Satır düzeyinde temizlik

| Adım | Etkilenen satır | Gerekçe |
|---|---|---|
| Birebir tekrar eden satırların silinmesi | 31.994 | Aynı satırın hem eğitim hem test setine düşmesi test başarısını yapay olarak yükseltir |
| Misafir sayısı 0 olan rezervasyonların silinmesi | 166 | Mantıksız kayıt |
| Negatif (−6,38) ve aşırı (5.400) günlük fiyatların silinmesi | 2 | Hatalı giriş; 99. yüzdelik değer ≈ 261 |
| "Undefined" pazar segmenti / dağıtım kanalının silinmesi | 5 | Anlamsız ve çok seyrek kategori |
| `meal` = "Undefined" değerinin "SC" ile birleştirilmesi | — | Veri setinin tanımına göre aynı anlamdadır |

Temizlik sonrasında **87.223 satır** kalmış, iptal oranı **%27,5** olmuştur. Bu kurallar sabit olduğu (veriden bir değer öğrenilmediği) için eğitim/test ayrımından önce uygulanmaları sızıntıya yol açmaz. Ücretsiz konaklamalar (`adr` = 0) ve günübirlik kullanımlar (0 gece) gerçek olabileceği için tutulmuştur.

### 4.2 Sütun seçimi

Bölüm 3.3'teki sızıntılı beş sütun modelden çıkarılmıştır. Ayrıca `arrival_date_year` sütunu, model gelecekteki yıllar için tahmin yapacağından ve görmediği yıl değerlerine genellenemeyeceğinden kullanılmamıştır; `arrival_date_week_number` ise ay bilgisiyle aynı bilgiyi taşıdığı için çıkarılmıştır.

### 4.3 Eksik değerler

| Sütun | Eksik oranı | Yöntem |
|---|---|---|
| `company` | %94,3 | Kimlik numarası yerine "şirket üzerinden mi?" (`has_company`) ikili özelliği üretildi |
| `agent` | %13,7 | "none" kategorisi + `has_agent` ikili özelliği |
| `country` | %0,4 | "Unknown" kategorisi |
| `children` | 4 satır | 0 (en sık değer) |

### 4.4 Özellik mühendisliği, kodlama ve ölçekleme

- **Yeni özellikler:** `total_nights` (toplam gece), `total_guests` (toplam misafir), `has_children`, `has_agent`, `has_company` ve ay adından üretilen `arrival_month` (1–12).
- **Kategorik kodlama:** 9 kategorik sütuna **one-hot encoding** uygulanmıştır. Label encoding, kategoriler arasında olmayan bir sıralama varsayacağı için tercih edilmemiştir. `country` (177 değer) ve `agent` gibi **yüksek kardinaliteli** sütunlarda her sütun için en sık 15 kategori tutulmuş, geri kalanlar tek bir "diğer" (*infrequent*) kategorisinde birleştirilmiştir. Eğitimde görülmeyen bir kategori de bu kategoriye atanır.
- **Ölçekleme:** 19 sayısal sütuna **StandardScaler** (z = (x − ortalama) / standart sapma) uygulanmıştır. Bu adım mesafe ve katsayı tabanlı modeller (KNN, SVM, Lojistik Regresyon) için gereklidir; ağaç tabanlı modeller ölçeklemeden etkilenmez.
- Sonuç olarak 28 model sütunu, dönüşüm sonrasında **84 özelliğe** dönüşmüştür.

### 4.5 Pipeline ve veri bölme

Tüm dönüşümler ve model, scikit-learn **`Pipeline`** nesnesinde birleştirilmiştir: özellik üretimi → (StandardScaler + OneHotEncoder) → model. Böylece ölçekleyicinin ortalama/standart sapma değerleri ve kodlayıcının kategori listesi **yalnızca eğitim verisinden** öğrenilir; çapraz doğrulamanın her katmanında bu adımlar yeniden fit edilir. Kaydedilen model dosyası ön işlemeyi de içerdiği için web uygulamasına girilen bir rezervasyona eğitimdekiyle birebir aynı dönüşümler uygulanır.

Veri, sınıf oranlarını korumak için **tabakalı** olarak **%80 eğitim (69.778)** ve **%20 test (17.445)** setlerine ayrılmıştır. Test seti yalnızca son değerlendirmede, bir kez kullanılmıştır.

## 5. Modeller

| Algoritma | Çalışma prensibi | Bu problemdeki rolü |
|---|---|---|
| **Lojistik Regresyon** | Özelliklerin ağırlıklı toplamını sigmoid fonksiyonundan geçirerek olasılık üretir; doğrusal karar sınırı öğrenir | Yorumlanabilir temel model |
| **K-En Yakın Komşu (KNN)** | Yeni örneği en yakın *k* komşusunun çoğunluk sınıfına atar | Mesafe tabanlı, parametrik olmayan yaklaşım |
| **Karar Ağacı** | Veriyi saflığı (Gini/entropi) en çok artıran sorularla tekrar tekrar böler | Yorumlanabilir, doğrusal olmayan model |
| **Random Forest** | Bootstrap örneklemleri ve rastgele özellik alt kümeleriyle eğitilen çok sayıda ağacın oylaması (*bagging*) | Tek ağacın varyansını azaltan topluluk modeli |
| **XGBoost** | Her yeni ağacın öncekilerin hatalarını düzelttiği sıralı ağaç topluluğu (*gradient boosting*) | Güçlü, düzenlileştirmeli topluluk modeli |
| **Destek Vektör Makinesi (SVM)** | Sınıfları en geniş marjla ayıran sınırı bulur; RBF çekirdeği ile doğrusal olmayan sınırlar öğrenir | Çekirdek tabanlı yaklaşım |

Ayrıca her rezervasyon için en sık sınıfı ("iptal yok") tahmin eden bir **temel model** (*DummyClassifier*) kurulmuştur. Bu model test setinde %72,5 doğruluk elde etmekte, ancak hiçbir iptali yakalayamamaktadır (F1 = 0). Bu sonuç, dengesiz veride doğruluğun neden yanıltıcı olduğunu göstermektedir.

SVM'nin eğitim süresi örnek sayısıyla yaklaşık karesel arttığı için SVM, eğitim setinden rastgele seçilen 20.000 satırlık bir örneklem üzerinde eğitilmiş ve diğer modellerle aynı test setinde değerlendirilmiştir.

## 6. Deneysel Düzen

### 6.1 Değerlendirme yöntemi ve ölçütler

Model karşılaştırması ve hiperparametre seçimi, eğitim seti üzerinde **tabakalı 5-katlı çapraz doğrulama** ile yapılmıştır. Her turda eğitim skoru da kaydedilerek aşırı öğrenme izlenmiştir.

| Ölçüt | Tanım | Bu problemdeki anlamı |
|---|---|---|
| Precision | TP / (TP + FP) | "İptal" denen rezervasyonlardan gerçekten iptal olanların oranı |
| Recall | TP / (TP + FN) | Gerçek iptallerin yakalanan oranı |
| F1 | 2·P·R / (P + R) | Precision ve recall dengesi (ana ölçüt) |
| ROC-AUC | ROC eğrisinin altındaki alan | Eşikten bağımsız ayırt etme gücü |
| Accuracy | Doğru tahminlerin oranı | Dengesiz veride yanıltıcı |

Yanlış negatif (kaçırılan iptal) boş kalan odaya, yanlış pozitif (yanlış alarm) ise gereksiz fazla rezervasyon riskine yol açtığı için iki hata türü de önemlidir; bu nedenle ikisini dengeleyen F1 skoru seçilmiştir.

### 6.2 Varsayılan hiperparametrelerle ilk karşılaştırma

| Model | CV Precision | CV Recall | CV F1 | CV ROC-AUC | Eğitim F1 |
|---|---|---|---|---|---|
| Random Forest | 0,661 | 0,727 | 0,693 | 0,886 | 0,991 |
| XGBoost | 0,595 | 0,811 | 0,686 | 0,887 | 0,748 |
| SVM | 0,546 | 0,803 | 0,650 | 0,847 | 0,680 |
| Lojistik Regresyon | 0,523 | 0,765 | 0,621 | 0,825 | 0,623 |
| Karar Ağacı | 0,588 | 0,588 | 0,588 | 0,716 | 0,994 |
| KNN | 0,622 | 0,537 | 0,576 | 0,795 | 0,710 |

Ağaç topluluk modelleri (Random Forest, XGBoost) belirgin şekilde öndedir. Sınırsız derinlikteki Karar Ağacı eğitim verisini neredeyse ezberlemekte (eğitim F1 = 0,994, doğrulama F1 = 0,588), Lojistik Regresyon ise eğitim ve doğrulama skorlarının eşit ama düşük olmasıyla eksik öğrenme belirtisi göstermektedir.

![Şekil 6: Varsayılan hiperparametrelerle CV skorları ve eğitim–doğrulama F1 karşılaştırması](sekiller/model_varsayilan.png)

### 6.3 Sınıf dengesizliği

Azınlık sınıfı (iptal) için üç yaklaşım Lojistik Regresyon ve XGBoost üzerinde karşılaştırılmıştır. SMOTE, sızıntıyı önlemek için `imblearn` pipeline'ı içinde ve yalnızca her çapraz doğrulama turunun eğitim kısmına uygulanmıştır.

| Model | Yöntem | Precision | Recall | F1 | ROC-AUC | Accuracy |
|---|---|---|---|---|---|---|
| Lojistik Regresyon | Yok | 0,655 | 0,440 | 0,526 | 0,823 | 0,782 |
| Lojistik Regresyon | Sınıf ağırlığı | 0,523 | 0,765 | **0,621** | 0,825 | 0,743 |
| Lojistik Regresyon | SMOTE | 0,525 | 0,758 | 0,620 | 0,824 | 0,744 |
| XGBoost | Yok | 0,724 | 0,613 | 0,664 | 0,887 | 0,829 |
| XGBoost | Sınıf ağırlığı | 0,595 | 0,811 | **0,686** | 0,887 | 0,796 |
| XGBoost | SMOTE | 0,700 | 0,647 | 0,672 | 0,885 | 0,826 |

Dengeleme yapılmadığında recall düşük kalmaktadır (Lojistik Regresyonda %44). Sınıf ağırlıklandırma recall'u ve F1 skorunu belirgin şekilde artırırken accuracy'yi düşürmektedir. ROC-AUC ise neredeyse değişmemektedir; yani dengeleme yöntemleri modelin ayırt etme gücünden çok karar sınırının konumunu etkilemektedir. Sınıf ağırlıklandırma, SMOTE'tan daha iyi veya eşit sonuç verdiği, yapay veri üretmediği ve ek hesaplama gerektirmediği için tüm modellerde kullanılmıştır (`class_weight="balanced"`, XGBoost'ta `scale_pos_weight`).

## 7. Hiperparametre Optimizasyonu

Arama uzayı küçük olan modellerde tüm kombinasyonları deneyen **GridSearchCV**, büyük olan modellerde rastgele kombinasyonlar deneyen **RandomizedSearchCV** kullanılmıştır. Her kombinasyon 5-katlı çapraz doğrulama ile F1 skoruna göre değerlendirilmiş ve en iyi kombinasyonla model eğitim setinin tamamında yeniden eğitilmiştir.

| Model | Yöntem | Arama uzayı | En iyi hiperparametreler |
|---|---|---|---|
| Lojistik Regresyon | Grid (15) | `alpha` ∈ {0,01; 0,1; 1; 10; 100}, `l1_ratio` ∈ {0; 0,5; 1} | `alpha` = 10 (C = 0,1), `l1_ratio` = 0,5 |
| KNN | Grid (8) | `n_neighbors` ∈ {5, 15, 25, 51}, `weights` ∈ {uniform, distance} | `n_neighbors` = 15, `weights` = distance |
| Karar Ağacı | Grid (30) | `max_depth` ∈ {5, 10, 15, 20, sınırsız}, `min_samples_leaf` ∈ {1, 10, 50}, `criterion` ∈ {gini, entropy} | entropy, sınırsız derinlik, `min_samples_leaf` = 50 |
| Random Forest | Random (20/144) | `n_estimators`, `max_depth`, `min_samples_leaf`, `max_features` | 200 ağaç, `max_depth` = 30, `min_samples_leaf` = 2, `max_features` = 0,3 |
| XGBoost | Random (30/1.728) | `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `colsample_bytree`, `min_child_weight` | 400 ağaç, `learning_rate` = 0,1, `max_depth` = 9, `colsample_bytree` = 0,6, `min_child_weight` = 5 |
| SVM | Grid (16) | `C` ∈ {0,1; 1; 10; 30}, `gamma` ∈ {scale; 0,01; 0,03; 0,1} | `C` = 30, `gamma` = 0,01 |

| Model | Varsayılan CV F1 | Optimize CV F1 | İyileşme |
|---|---|---|---|
| Random Forest | 0,693 | **0,701** | +0,008 |
| XGBoost | 0,686 | 0,699 | +0,012 |
| SVM | 0,650 | 0,654 | +0,004 |
| Karar Ağacı | 0,588 | 0,652 | **+0,064** |
| Lojistik Regresyon | 0,621 | 0,622 | +0,001 |
| KNN | 0,576 | 0,594 | +0,017 |

![Şekil 7: Hiperparametre optimizasyonu öncesi ve sonrası CV F1](sekiller/model_ayar.png)

En büyük iyileşme, aşırı öğrenmeye en yatkın model olan Karar Ağacında elde edilmiştir: `min_samples_leaf` = 50, her yaprakta en az 50 örnek olmasını zorunlu kılarak düzenlileştirme etkisi yapmıştır. Lojistik Regresyonun neredeyse hiç iyileşmemesi, sınırlamanın hiperparametrelerden değil modelin doğrusal yapısından kaynaklandığını göstermektedir. Genel olarak bu veri setinde model türünün seçimi ve veri hazırlığı, hiperparametre ayarından daha belirleyici olmuştur.

## 8. Sonuçlar ve Model Karşılaştırması

### 8.1 Model seçimi ve test sonuçları

Final model, test skoruna göre değil **çapraz doğrulama F1 skoruna göre** seçilmiştir; test setine bakılarak yapılan seçim, raporlanan test başarısını iyimser hale getirirdi. En yüksek CV F1 skoruna sahip model **Random Forest**'tır (0,701). Tüm optimize edilmiş modellerin test seti sonuçları:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | **0,825** | 0,652 | 0,780 | **0,710** | **0,898** |
| XGBoost | 0,815 | 0,629 | 0,796 | 0,703 | 0,897 |
| Karar Ağacı | 0,771 | 0,558 | 0,814 | 0,662 | 0,867 |
| SVM | 0,768 | 0,554 | 0,810 | 0,658 | 0,862 |
| Lojistik Regresyon | 0,749 | 0,530 | 0,766 | 0,627 | 0,832 |
| KNN | 0,804 | 0,685 | 0,532 | 0,599 | 0,834 |
| Temel model | 0,725 | 0,000 | 0,000 | 0,000 | 0,500 |

Test skorları çapraz doğrulama skorlarına çok yakındır (Random Forest: CV 0,701 → test 0,710). Bu durum, çapraz doğrulamanın yeni veri üzerindeki performansı güvenilir şekilde tahmin ettiğini göstermektedir. Random Forest ile XGBoost arasındaki fark çok küçüktür ve pratikte iki model eşdeğer performanstadır.

![Şekil 8: Test seti karışıklık matrisleri](sekiller/model_karisiklik.png)

Random Forest'ın karışıklık matrisine göre test setindeki 4.801 iptalden **3.745'i doğru tahmin edilmiş**, 1.056'sı kaçırılmıştır (recall = %78). Modelin "iptal" dediği 5.742 rezervasyonun 3.745'i gerçekten iptal edilmiş, 1.997'si yanlış alarm olmuştur (precision = %65). KNN en yüksek precision değerine sahip olmakla birlikte iptallerin neredeyse yarısını kaçırmakta; Karar Ağacı ve SVM ise en yüksek recall değerlerine ulaşmakla birlikte çok sayıda yanlış alarm üretmektedir.

![Şekil 9: Test seti ROC eğrileri](sekiller/model_roc.png)

### 8.2 Aşırı öğrenme analizi

| Model | Eğitim F1 | CV F1 | Test F1 |
|---|---|---|---|
| Random Forest | 0,909 | 0,701 | 0,710 |
| XGBoost | 0,823 | 0,699 | 0,703 |
| Karar Ağacı | 0,687 | 0,652 | 0,662 |
| SVM | 0,687 | 0,654 | 0,658 |
| Lojistik Regresyon | 0,623 | 0,622 | 0,627 |
| KNN | 0,994 | 0,594 | 0,599 |

- **Lojistik Regresyon:** Eğitim ve test skorları eşittir; aşırı öğrenme yoktur, ancak skorların düşük olması eksik öğrenmeye (yüksek yanlılık) işaret etmektedir.
- **Karar Ağacı:** Varsayılan ayarlardaki eğitim (0,994) ile doğrulama (0,588) arasındaki 0,41'lik fark, optimizasyon sonrasında 0,035'e inmiş; test skoru 0,662'ye yükselmiştir.
- **Random Forest:** Eğitim ve test skorları arasında fark olmasına rağmen CV ve test skorları tutarlıdır; topluluk modellerinde yüksek eğitim skoru olağandır.
- **KNN:** Eğitim skorunun 0,994 olması bir aşırı öğrenme göstergesi değildir: `weights = distance` ayarında her eğitim örneği kendisinin mesafesi 0 olan en yakın komşusudur ve eğitim verisindeki tahminler her zaman doğru çıkar.

Karar ağacının derinliğine göre çizilen doğrulama eğrisi (Şekil 10), yanlılık–varyans ödünleşimini göstermektedir: derinlik 6'ya kadar her iki skor da düşüktür (eksik öğrenme), doğrulama skoru derinlik 15 civarında en yüksek değerine ulaşır, daha derin ağaçlarda ise eğitim skoru 1'e yaklaşırken doğrulama skoru düşer (aşırı öğrenme).

![Şekil 10: Karar ağacında derinliğe göre eğitim ve doğrulama F1 skorları](sekiller/model_dogrulama_egrisi.png)

### 8.3 Özellik önemi

Random Forest'ta en önemli özellikler `lead_time` (0,17), Portekiz (`country_PRT`, 0,11), günlük fiyat (`adr`, 0,09) ve özel istek sayısıdır (0,07). Lojistik Regresyon katsayıları da aynı tabloyu doğrulamaktadır: Portekiz, iade edilmez depozito, belirli acenteler ve önceki iptaller iptal olasılığını artırırken depozitosuz rezervasyon, özel istekler ve doğrudan rezervasyon kanalı azaltmaktadır. Bu sonuçlar keşifsel veri analizindeki bulgularla tutarlıdır. Safsızlık azalmasına dayalı önem ölçüsünün sürekli değişkenleri olduğundan önemli gösterebildiği (örneğin ayın günü) de dikkate alınmalıdır.

![Şekil 11: Random Forest özellik önemleri ve Lojistik Regresyon katsayıları](sekiller/model_onem.png)

### 8.4 Karar eşiği

| Eşik | Precision | Recall | F1 | "İptal" denen oran |
|---|---|---|---|---|
| 0,3 | 0,526 | 0,915 | 0,668 | %47,8 |
| 0,4 | 0,587 | 0,853 | 0,696 | %40,0 |
| **0,5** | **0,652** | **0,780** | **0,710** | %32,9 |
| 0,6 | 0,708 | 0,683 | 0,695 | %26,5 |
| 0,7 | 0,769 | 0,572 | 0,656 | %20,5 |
| 0,8 | 0,833 | 0,427 | 0,565 | %14,1 |

Eşik düşürüldükçe recall artmakta, precision azalmaktadır. F1 skoru varsayılan 0,5 eşiğinde en yüksek değerini almaktadır. Kaçırılan iptalin maliyeti yüksek olan bir otel daha düşük, yanlış alarmın maliyeti yüksek olan bir otel daha yüksek bir eşik seçebilir. Bu nedenle web uygulaması yalnızca sınıf kararını değil, iptal olasılığını ve risk seviyesini de göstermektedir.

## 9. Ek Analizler

### 9.1 Veri sızıntısı deneyi

Sızıntı şüphesiyle çıkarılan sütunlar final modele geri eklendiğinde test skorları yükselmiştir:

| Model | Test F1 | Test ROC-AUC |
|---|---|---|
| Final model (sızıntısız) | 0,710 | 0,898 |
| + `required_car_parking_spaces` | 0,728 | 0,911 |
| + `required_car_parking_spaces` + `booking_changes` | 0,731 | 0,912 |

Bu artış gerçek değildir: söz konusu bilgiler rezervasyon anında mevcut olmadığından gerçek kullanımda model yanlış çıkarımlar yapacaktır. Deney, EDA'daki sütun çıkarma kararlarını desteklemekte ve yüksek bir test skorunun tek başına başarı göstergesi olmadığını, sızıntının belirtisi de olabileceğini göstermektedir.

### 9.2 Zamana göre doğrulama

Rastgele ayırmada eğitim ve test setleri aynı dönemden gelmektedir. Gerçek kullanımı taklit etmek için final model 2015–2016 varışlı rezervasyonlarla (55.591) eğitilmiş ve 2017 varışlı rezervasyonlarla (31.632) test edilmiştir. Bu durumda F1 skoru 0,710'dan **0,598'e**, ROC-AUC 0,898'den **0,803'e** düşmüştür. Temel neden **dağılım kaymasıdır** (*data drift*): iptal oranı yıllar içinde %20'den %32'ye yükselmiştir. Ayrıca eğitim verisi daha azdır ve 2017 verisi yalnızca Ocak–Ağustos aylarını kapsamaktadır. Bu sonuç, rastgele ayırma ile ölçülen başarının gerçek kullanım için iyimser bir tahmin olduğunu ve modelin düzenli olarak güncel verilerle yeniden eğitilmesi gerektiğini göstermektedir.

## 10. Web Uygulaması

Final model, Python tabanlı **Streamlit** kütüphanesiyle geliştirilen üç sayfalı bir web uygulamasına entegre edilmiştir (`app/`). Uygulama `streamlit run app/app.py` komutuyla çalıştırılır.

**Çalışma mantığı:**

1. Eğitilmiş pipeline (ön işleme + Random Forest) `models/final_model.joblib` dosyasından `joblib` ile yüklenir ve önbelleğe alınır (`st.cache_resource`), böylece her etkileşimde yeniden yüklenmez.
2. Kullanıcının forma girdiği bilgiler, eğitim verisindeki ham sütun adlarıyla tek satırlık bir veri çerçevesine dönüştürülür. Giriş/çıkış tarihlerinden hafta sonu ve hafta içi gece sayıları, rezervasyon tarihi ile giriş tarihi arasındaki farktan `lead_time` hesaplanır.
3. Bu satır doğrudan pipeline'a verilir; eksik değer doldurma, özellik üretimi, kodlama ve ölçekleme pipeline içinde eğitimdekiyle aynı şekilde uygulanır ve `predict_proba` ile iptal olasılığı elde edilir.
4. Girdiler doğrulanır (örneğin çıkış tarihi giriş tarihinden önce olamaz, misafir sayısı 0 olamaz).

**Sayfalar:**

- **İptal Tahmini:** Rezervasyon formu; iptal olasılığı, risk seviyesi (%30 altı düşük, %30–50 orta, %50 ve üzeri yüksek), model kararı, otel için öneri ve tahmine en çok etki eden faktörler. Hazır yüksek ve düşük riskli örnekler bulunur.
- **Model Karşılaştırma:** Altı modelin test metrikleri, hiperparametre optimizasyonunun etkisi, ROC eğrileri, seçilebilir karışıklık matrisleri, özellik önemleri ve seçilen hiperparametreler. Bu sayfa modelleri yeniden eğitmez; modelleme notebook'unun kaydettiği `models/model_sonuclari.json` dosyasını okur.
- **Veri Analizi:** İptal oranının rezervasyon özelliklerine göre dağılımı (otel türüne göre filtrelenebilir) ve veri hazırlama özeti.

![Şekil 12: İptal Tahmini sayfası — rezervasyon formu](sekiller/uygulama_form.jpg)

**Tahminin açıklanması:** Her tahmine etki eden faktörler **SHAP** (*SHapley Additive exPlanations*) yöntemiyle hesaplanmaktadır. SHAP, modelin ortalama tahmininden bu rezervasyonun tahminine kadar olan farkı özellikler arasında paylaştırır; ortalama tahmin ile tüm katkıların toplamı tahmin edilen olasılığa eşittir. One-hot kodlanmış sütunların ve birbirine bağlı sütunların (pazar segmenti, dağıtım kanalı, acente) katkıları tek bir başlık altında toplanmıştır. Geliştirme sırasında önce her özelliği "tipik" bir değere çekip olasılık değişimine bakan daha basit bir yöntem denenmiş, ancak bu yöntemin Random Forest'ın seyrek bölgelerinde veriyle çelişen sonuçlar verdiği (örneğin tekrar gelen misafir olmanın riski artırıyor görünmesi) gözlemlenerek SHAP'e geçilmiştir. Şekil 13'teki yüksek riskli örnekte iptal olasılığı %74,5'tir ve en büyük katkı misafirin önceki iptalinden (+16 puan) gelmektedir.

![Şekil 13: Yüksek riskli örnek rezervasyon için tahmin sonucu ve SHAP katkıları](sekiller/uygulama_sonuc.jpg)

![Şekil 14: Model Karşılaştırma sayfası](sekiller/uygulama_karsilastirma.jpg)

![Şekil 15: Veri Analizi sayfası](sekiller/uygulama_veri_analizi.jpg)

## 11. Tartışma ve Sınırlılıklar

- **Model performansı:** Final model, iptallerin %78'ini yakalamakta ve temel modele göre belirgin bir iyileşme sağlamaktadır. Ancak yanlış alarm oranı (precision %65) göz önüne alındığında, model kararları otomatik bir işlem yerine teyit iletişimi gibi düşük maliyetli önlemleri yönlendirmek için kullanılmalıdır.
- **Dağılım kayması:** Zamana göre doğrulamadaki performans düşüşü, iptal davranışının zamanla değiştiğini göstermektedir. Gerçek kullanımda modelin performansı izlenmeli ve model periyodik olarak güncel verilerle yeniden eğitilmelidir.
- **Genellenebilirlik:** Veri yalnızca Portekiz'deki iki otele ve 2015–2017 dönemine aittir; sonuçların başka otellere ve günümüze genellenebilirliği bilinmemektedir.
- **Veri kalitesi:** Rezervasyon numarası bulunmadığı için tekrar eden satırların bir kısmı gerçekte farklı rezervasyonlar olabilir. İade edilmez depozitolu rezervasyonların beklenmedik şekilde yüksek iptal oranı, veri kaydına özgü bir durum olabilir.
- **Hesaplama kısıtı:** SVM, eğitim süresi nedeniyle verinin bir örneklemiyle eğitilmiştir; tüm veriyle eğitilseydi performansı bir miktar artabilirdi.

## 12. Sonuç

Bu çalışmada otel rezervasyonlarının iptal edilip edilmeyeceği, rezervasyon anında bilinen bilgilerle tahmin edilmiştir. Keşifsel veri analizi, verinin dörtte birinin tekrar ettiğini ve beş sütunun veri sızıntısı yarattığını ortaya koymuş; bu bulgular doğrultusunda yapılan ön işleme, gerçek kullanımı yansıtan güvenilir bir değerlendirme sağlamıştır. Altı algoritma arasında ağaç tabanlı topluluk modelleri en iyi sonuçları vermiş, çapraz doğrulama F1 skoruna göre seçilen Random Forest test setinde F1 = 0,710 ve ROC-AUC = 0,898 değerlerine ulaşmıştır. Model, olasılık, risk seviyesi ve SHAP tabanlı açıklamalar sunan bir web uygulamasına entegre edilmiştir.

**Gelecek çalışmalar:** Zamana dayalı doğrulama ile model seçimi, permutation importance ve SHAP ile kapsamlı global yorumlama, karar eşiğinin otelin gerçek maliyetlerine göre belirlenmesi, LightGBM/CatBoost gibi ek algoritmaların denenmesi ve uygulamanın bir bulut platformunda yayımlanması.

## Kaynaklar

1. Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. https://doi.org/10.1016/j.dib.2018.11.126
2. Mostipak, J. (2020). *Hotel booking demand* [Veri seti]. Kaggle. https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand
3. Pedregosa, F. vd. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
4. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
5. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794.
6. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
7. Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.
8. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. *Journal of Artificial Intelligence Research*, 16, 321–357.
9. Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. *Journal of Machine Learning Research*, 18(17), 1–5.
10. Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems*, 30.
11. Streamlit. (2026). *Streamlit documentation*. https://docs.streamlit.io
