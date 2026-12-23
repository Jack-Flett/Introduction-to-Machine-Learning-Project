"""Model Karşılaştırma sayfası: eğitilen altı modelin test sonuçları (models/model_sonuclari.json)."""

import altair as alt
import pandas as pd
import streamlit as st

from yardimci import sayi, sonuclari_yukle

sonuc = sonuclari_yukle()
final = sonuc["final_model"]
metrik = pd.DataFrame(sonuc["test_metrikleri"]).T
modeller = [m for m in metrik.index if m in sonuc["cv_ayarli_f1"]]

st.title("Model Karşılaştırma")
st.write(
    f"Altı sınıflandırma algoritması, {sayi(sonuc['veri']['egitim_satir'])} rezervasyonluk eğitim setinde "
    "5-katlı çapraz doğrulama ile karşılaştırıldı ve hiperparametreleri optimize edildi. Aşağıdaki sonuçlar, "
    f"modellerin eğitimde hiç görmediği **{sayi(sonuc['veri']['test_satir'])} rezervasyonluk test seti** üzerindedir. "
    "Final model, çapraz doğrulama F1 skoruna göre seçildi."
)

# ------------------------------------------------------------------ özet
f = metrik.loc[final]
k = st.columns([1.6, 1, 1, 1, 1])
k[0].metric("Final model", final)
k[1].metric("F1", f"{f['F1']:.3f}")
k[2].metric("ROC-AUC", f"{f['ROC-AUC']:.3f}")
k[3].metric("Recall", f"{f['Recall']:.3f}", help="Gerçek iptallerin yakalanan oranı")
k[4].metric("Precision", f"{f['Precision']:.3f}", help="'İptal' denen rezervasyonlardan gerçekten iptal olanların oranı")

# ------------------------------------------------------------------ metrik tablosu
st.subheader("Test seti metrikleri")
st.dataframe(
    metrik.style.format("{:.3f}").background_gradient(cmap="Oranges", subset=["F1", "ROC-AUC"]),
    width="stretch",
)
st.caption(
    "Temel model (Dummy) her rezervasyon için 'iptal yok' tahmin eder: doğruluğu yüksek görünse de hiçbir iptali "
    "yakalayamaz. Bu yüzden ana ölçüt olarak F1 ve ROC-AUC kullanıldı."
)

g1, g2 = st.columns(2, gap="large")

with g1:
    st.subheader("Metriklere göre karşılaştırma")
    secili = st.multiselect("Metrikler", ["F1", "ROC-AUC", "Precision", "Recall", "Accuracy"],
                            default=["F1", "ROC-AUC"])
    uzun = metrik.loc[modeller, secili].reset_index(names="Model").melt("Model", var_name="Metrik", value_name="Değer")
    st.altair_chart(
        alt.Chart(uzun).mark_bar().encode(
            y=alt.Y("Model:N", sort=modeller, title=None),
            yOffset="Metrik:N",
            x=alt.X("Değer:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("Metrik:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Model", "Metrik", alt.Tooltip("Değer:Q", format=".3f")],
        ).properties(height=420),
        width="stretch",
    )

with g2:
    st.subheader("Hiperparametre optimizasyonunun etkisi")
    ayar = pd.DataFrame({
        "Varsayılan": sonuc["cv_varsayilan_f1"],
        "Optimize edilmiş": sonuc["cv_ayarli_f1"],
    }).loc[modeller].reset_index(names="Model").melt("Model", var_name="Ayar", value_name="CV F1")
    st.caption("Eğitim setinde 5-katlı çapraz doğrulama F1 skoru (önce / sonra). Eksen 0,5'ten başlıyor.")
    st.altair_chart(
        alt.Chart(ayar).mark_bar(clip=True).encode(
            y=alt.Y("Model:N", sort=modeller, title=None),
            yOffset=alt.YOffset("Ayar:N", sort=["Varsayılan", "Optimize edilmiş"]),
            x=alt.X("CV F1:Q", scale=alt.Scale(domain=[0.5, 0.75]), title="CV F1"),
            color=alt.Color("Ayar:N", sort=["Varsayılan", "Optimize edilmiş"],
                            scale=alt.Scale(range=["#8C8C8C", "#DD8452"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Model", "Ayar", alt.Tooltip("CV F1:Q", format=".3f")],
        ).properties(height=420),
        width="stretch",
    )

# ------------------------------------------------------------------ ROC ve karışıklık matrisi
g3, g4 = st.columns(2, gap="large")

with g3:
    st.subheader("ROC eğrileri")
    roc = pd.concat([
        pd.DataFrame({"FPR": v["fpr"], "TPR": v["tpr"],
                      "Model": f"{ad} (AUC = {metrik.loc[ad, 'ROC-AUC']:.3f})"})
        for ad, v in sonuc["roc_egrileri"].items()
    ])
    cizgi = alt.Chart(roc).mark_line().encode(
        x=alt.X("FPR:Q", title="Yanlış pozitif oranı (FPR)"),
        y=alt.Y("TPR:Q", title="Doğru pozitif oranı (Recall)"),
        color=alt.Color("Model:N", legend=alt.Legend(orient="bottom", columns=1, title=None, labelLimit=400)),
    )
    kosegen = alt.Chart(pd.DataFrame({"FPR": [0, 1], "TPR": [0, 1]})).mark_line(
        strokeDash=[5, 5], color="gray").encode(x="FPR:Q", y="TPR:Q")
    st.altair_chart((cizgi + kosegen).properties(height=480), width="stretch")
    st.caption("Kesikli çizgi rastgele tahmini (AUC = 0,5) gösterir. Eğri sol üst köşeye ne kadar yakınsa model o kadar iyi.")

with g4:
    st.subheader("Karışıklık matrisi")
    secilen = st.selectbox("Model", modeller, index=modeller.index(final))
    (tn, fp), (fn, tp) = sonuc["karisiklik_matrisleri"][secilen]
    km = pd.DataFrame([
        {"Gerçek": "İptal yok", "Tahmin": "İptal yok", "Sayı": tn, "Açıklama": "Doğru negatif"},
        {"Gerçek": "İptal yok", "Tahmin": "İptal", "Sayı": fp, "Açıklama": "Yanlış alarm (FP)"},
        {"Gerçek": "İptal", "Tahmin": "İptal yok", "Sayı": fn, "Açıklama": "Kaçırılan iptal (FN)"},
        {"Gerçek": "İptal", "Tahmin": "İptal", "Sayı": tp, "Açıklama": "Doğru pozitif"},
    ])
    km["Etiket"] = km["Sayı"].map(sayi)
    taban = alt.Chart(km).encode(
        x=alt.X("Tahmin:N", sort=["İptal yok", "İptal"], axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Gerçek:N", sort=["İptal yok", "İptal"]),
    )
    kutular = taban.mark_rect().encode(color=alt.Color("Sayı:Q", scale=alt.Scale(scheme="blues"), legend=None),
                                       tooltip=["Açıklama", alt.Tooltip("Etiket:N", title="Sayı")])
    yazi = taban.mark_text(fontSize=18).encode(
        text="Etiket:N",
        color=alt.condition(alt.datum["Sayı"] > (tn + fp + fn + tp) / 4, alt.value("white"), alt.value("black")),
    )
    st.altair_chart((kutular + yazi).properties(height=300), width="stretch")
    st.markdown(
        f"- **Doğru tahmin edilen iptaller:** {sayi(tp)}\n"
        f"- **Kaçırılan iptaller (FN):** {sayi(fn)}. Otel bu odaları dolu sanar, oda boş kalabilir.\n"
        f"- **Yanlış alarmlar (FP):** {sayi(fp)}. Misafir gelir; bu oda için fazla rezervasyon alındıysa sorun çıkar."
    )

# ------------------------------------------------------------------ özellik önemi ve hiperparametreler
g5, g6 = st.columns(2, gap="large")

with g5:
    st.subheader(f"{final}: en önemli 20 özellik")
    onem = pd.Series(sonuc["ozellik_onemi"]).rename_axis("Özellik").reset_index(name="Önem")
    st.altair_chart(
        alt.Chart(onem).mark_bar(color="#DD8452").encode(
            x=alt.X("Önem:Q"),
            y=alt.Y("Özellik:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260)),
            tooltip=["Özellik", alt.Tooltip("Önem:Q", format=".3f")],
        ).properties(height=520),
        width="stretch",
    )
    st.caption(
        "Safsızlık azalmasına dayalı önem (impurity-based importance). Bu ölçü, çok farklı değer alabilen "
        "sürekli özellikleri olduğundan önemli gösterebilir."
    )

with g6:
    st.subheader("Seçilen hiperparametreler")
    for ad in modeller:
        parametreler = sonuc["en_iyi_parametreler"][ad]
        st.markdown(f"**{ad}**  \n" + " · ".join(f"`{k} = {v}`" for k, v in parametreler.items()))
    st.caption(
        "Lojistik Regresyon, KNN, Karar Ağacı ve SVM için grid search; Random Forest (20 deneme) ve XGBoost "
        "(30 deneme) için random search kullanıldı. SVM, eğitim süresi nedeniyle 20.000 satırlık bir örneklemle "
        "eğitildi. Ayrıntılar: `notebooks/02_modelleme.ipynb`."
    )
