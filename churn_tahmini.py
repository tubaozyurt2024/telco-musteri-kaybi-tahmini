"""
Telco Müşteri Kaybı (Churn) Tahmini - Uçtan Uca Makine Öğrenmesi Projesi
========================================================================

AMAÇ
    Bir telekom şirketinin müşteri bilgilerinden (sözleşme türü, abonelik süresi,
    aldığı hizmetler, ücretler) yola çıkarak hangi müşterilerin şirketten
    ayrılacağını (churn) tahmin etmek. Problem türü: İKİLİ SINIFLANDIRMA.

KULLANILAN KÜTÜPHANELER
    pandas, numpy   : veri okuma, inceleme ve dönüştürme
    scikit-learn    : ön işleme, modelleme, çapraz doğrulama, hiperparametre arama
    matplotlib      : grafikler

ÇALIŞTIRMA ADIMLARI
    1) pip install -r requirements.txt
    2) python churn_tahmini.py
    Sonuçlar ekrana yazdırılır, grafikler ve tablolar "outputs" klasörüne kaydedilir.

NOT (veri sızıntısı)
    Aykırı değer sınırları, ölçekleme, encoding ve öznitelik seçimi bir Pipeline
    içindedir. Böylece bu adımlar yalnızca eğitim verisinden öğrenilir;
    validation ve test kümelerinden modele bilgi sızmaz.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Grafikleri pencere açmadan dosyaya kaydetmek için
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

# --------------------------------------------------------------------------
# Sabitler
# --------------------------------------------------------------------------
RANDOM_STATE = 42
PROJE_KLASORU = Path(__file__).resolve().parent
VERI_YOLU = PROJE_KLASORU / "data" / "telco_churn.csv"
CIKTI_KLASORU = PROJE_KLASORU / "outputs"
HEDEF = "Churn"

MAVI, KIRMIZI, GRI = "#257de0", "#ec4647", "#b9b8b3"

EK_HIZMETLER = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 30)


def baslik(metin):
    """Konsol çıktısını bölümlere ayırır."""
    print(f"\n{'=' * 78}\n{metin}\n{'=' * 78}")


def grafik_kaydet(fig, dosya_adi):
    """Grafiği outputs klasörüne kaydeder."""
    fig.tight_layout()
    fig.savefig(CIKTI_KLASORU / dosya_adi, dpi=150)
    plt.close(fig)


def eksen_sadelestir(ax):
    """Grafiklerdeki gereksiz çerçeve çizgilerini kaldırır."""
    ax.spines[["top", "right"]].set_visible(False)


# --------------------------------------------------------------------------
# Soru 2-3-4: Veriyi okuma, hedef değişken ve temel inceleme
# --------------------------------------------------------------------------
def veriyi_oku_ve_incele():
    baslik("SORU 2-3-4 | VERİ SETİ, HEDEF DEĞİŞKEN VE TEMEL İNCELEME")
    df = pd.read_csv(VERI_YOLU)

    print("Veri seti : Telco Customer Churn (IBM örnek veri seti)")
    print("Problem   : Müşterinin şirketten ayrılıp ayrılmayacağını tahmin etmek")
    print(f"Hedef     : {HEDEF} (Yes = ayrıldı, No = kaldı)")
    print("Tür       : İKİLİ SINIFLANDIRMA")

    print(f"\nSatır sayısı: {df.shape[0]}, sütun sayısı: {df.shape[1]}")
    print("\nİlk 5 satır:\n", df.head())
    print("\nVeri tipleri:\n", df.dtypes)
    print("\nSayısal değişkenlerin temel istatistikleri:\n", df.describe().round(2))
    print("\nKategorik değişkenlerin özeti:\n",
          df.select_dtypes(exclude="number").describe().T)

    oranlar = df[HEDEF].value_counts(normalize=True).mul(100).round(2)
    print("\nHedef dağılımı (%):\n", oranlar)
    print("Yorum: Sınıflar dengesiz. Bu yüzden yalnızca accuracy'ye bakmak yanıltıcı "
          "olur;\nprecision, recall, F1 ve ROC-AUC da izlenecek.")
    return df


# --------------------------------------------------------------------------
# Soru 5: Eksik değerler ve temizlik
# --------------------------------------------------------------------------
def veriyi_temizle(df):
    baslik("SORU 5 | EKSİK DEĞER KONTROLÜ VE TEMİZLİK")
    df = df.copy()
    print("İlk bakışta eksik değer sayısı:", int(df.isna().sum().sum()))

    # TotalCharges metin olarak okunuyor; çünkü bazı hücrelerde boşluk karakteri var.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    eksik = df["TotalCharges"].isna()
    print("TotalCharges sayıya çevrilince ortaya çıkan eksik değer:", int(eksik.sum()))
    print("Bu satırlardaki tenure değerleri:", df.loc[eksik, "tenure"].unique())

    # Hepsi tenure = 0, yani henüz ilk faturası kesilmemiş müşteriler.
    # Bu yüzden ortalama/medyan yerine anlamlı değer olan 0 ile dolduruyoruz.
    df["TotalCharges"] = df["TotalCharges"].fillna(0)
    print("Yorum: Bu müşteriler yeni abone (tenure = 0), toplam ödemeleri 0 ile "
          "dolduruldu.")
    print("Kalan eksik değer:", int(df.isna().sum().sum()))

    print("Tekrar eden customerID sayısı:", int(df["customerID"].duplicated().sum()))
    df = df.drop(columns="customerID")  # Kimlik bilgisi, tahmin gücü yok

    # "No internet service" bilgisi zaten InternetService sütununda var;
    # aynı bilgiyi 6 sütunda tekrar etmemek için "No" yapıyoruz.
    df[EK_HIZMETLER] = df[EK_HIZMETLER].replace("No internet service", "No")
    df["MultipleLines"] = df["MultipleLines"].replace("No phone service", "No")

    df[HEDEF] = df[HEDEF].map({"No": 0, "Yes": 1})
    return df


# --------------------------------------------------------------------------
# Soru 9: Öznitelik mühendisliği
# --------------------------------------------------------------------------
def oznitelik_uret(df):
    baslik("SORU 9 | ÖZNİTELİK MÜHENDİSLİĞİ")
    df = df.copy()

    # 1) Müşterinin kullandığı ek hizmet sayısı (toplam değer)
    df["EkHizmetSayisi"] = (df[EK_HIZMETLER] == "Yes").sum(axis=1)

    # 2) Güncel ücretin geçmiş ortalama ücretten farkı (zam göstergesi)
    #    tenure = 0 ise geçmiş ödeme olmadığı için fark 0 kabul edilir.
    gecmis_ortalama = df["TotalCharges"] / df["tenure"].replace(0, np.nan)
    df["UcretDegisimi"] = (df["MonthlyCharges"] - gecmis_ortalama).fillna(0)

    # 3) Abonelik süresi grubu (süre). Churn ile süre ilişkisi doğrusal değildir.
    df["AbonelikGrubu"] = pd.cut(
        df["tenure"], bins=[-1, 12, 24, 48, np.inf],
        labels=["0-12 ay", "13-24 ay", "25-48 ay", "49+ ay"],
    ).astype(str)

    # 4) Otomatik ödeme kullanıyor mu? (iki otomatik yöntemi tek bilgide toplar)
    df["OtomatikOdeme"] = np.where(
        df["PaymentMethod"].str.contains("automatic"), "Yes", "No")

    print("Üretilen öznitelikler: EkHizmetSayisi, UcretDegisimi, AbonelikGrubu, "
          "OtomatikOdeme")
    print(df[["EkHizmetSayisi", "UcretDegisimi", "AbonelikGrubu",
              "OtomatikOdeme"]].head())
    return df


# --------------------------------------------------------------------------
# Soru 11: Train / validation / test ayrımı
# --------------------------------------------------------------------------
def veriyi_ayir(df):
    baslik("SORU 11 | TRAIN / VALIDATION / TEST AYRIMI (60 / 20 / 20, stratify)")
    X, y = df.drop(columns=HEDEF), df[HEDEF]
    X_gecici, X_test, y_gecici, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_gecici, y_gecici, test_size=0.25, stratify=y_gecici,
        random_state=RANDOM_STATE)

    for ad, hedef in [("Train", y_train), ("Validation", y_val), ("Test", y_test)]:
        print(f"{ad:<11}: {len(hedef):>5} satır | churn oranı: %{hedef.mean() * 100:.2f}")
    return X_train, X_val, X_test, y_train, y_val, y_test


# --------------------------------------------------------------------------
# Keşifsel analiz (yalnızca eğitim verisi üzerinde)
# --------------------------------------------------------------------------
def kesifsel_analiz(X_train, y_train):
    baslik("KEŞİFSEL ANALİZ | GRUPLARA GÖRE CHURN ORANI (eğitim verisi)")
    sutunlar = {"Contract": "Sözleşme türü", "AbonelikGrubu": "Abonelik süresi",
                "InternetService": "İnternet hizmeti"}
    fig, eksenler = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    for ax, (sutun, ad) in zip(eksenler, sutunlar.items()):
        oran = y_train.groupby(X_train[sutun]).mean().mul(100)
        print(f"\n{ad} - churn oranı (%):\n{oran.round(1).to_string()}")
        cubuklar = ax.bar(oran.index, oran.values, color=MAVI, width=0.55)
        ax.bar_label(cubuklar, fmt="%%%.0f", padding=2)
        ax.set_title(ad)
        eksen_sadelestir(ax)
    eksenler[0].set_ylabel("Churn oranı (%)")
    grafik_kaydet(fig, "01_churn_oranlari.png")


# --------------------------------------------------------------------------
# Soru 7: Aykırı değerler
# --------------------------------------------------------------------------
class IQRSinirlayici(TransformerMixin, BaseEstimator):
    """Değerleri [Q1 - 1.5*IQR, Q3 + 1.5*IQR] aralığına çeker (sınırlandırma)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        self.alt_ = (q1 - 1.5 * (q3 - q1)).to_numpy()
        self.ust_ = (q3 + 1.5 * (q3 - q1)).to_numpy()
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.alt_, self.ust_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def aykiri_deger_incele(X_train, sayisal):
    baslik("SORU 7 | AYKIRI DEĞER İNCELEMESİ (IQR yöntemi, eğitim verisi)")
    sinir = IQRSinirlayici().fit(X_train[sayisal])
    maske = (X_train[sayisal] < sinir.alt_) | (X_train[sayisal] > sinir.ust_)
    print(pd.DataFrame({
        "alt_sinir": sinir.alt_.round(2), "ust_sinir": sinir.ust_.round(2),
        "min": X_train[sayisal].min().round(2), "max": X_train[sayisal].max().round(2),
        "aykiri_sayisi": maske.sum(), "aykiri_%": maske.mean().mul(100).round(2),
    }, index=sayisal))
    print("Yorum: Orijinal sayısal değişkenlerde aykırı değer yok; yalnızca türetilen\n"
          "UcretDegisimi'nde var. Bunlar hatalı kayıt değil, ücreti belirgin değişen "
          "müşterilerdir.\nBu yüzden satır silmek yerine değerler Pipeline içinde IQR "
          "sınırlarına çekilir (capping).")


# --------------------------------------------------------------------------
# Soru 6-8-10: Encoding, ölçekleme ve öznitelik seçimi
# --------------------------------------------------------------------------
def on_isleyici_olustur(sayisal, kategorik):
    """Sayısal: sınırlandırma + ölçekleme. Kategorik: One-Hot Encoding."""
    sayisal_hat = Pipeline([
        ("aykiri", IQRSinirlayici()),
        ("olcekleme", StandardScaler()),
    ])
    return ColumnTransformer([
        ("sayisal", sayisal_hat, sayisal),
        # İki değerli sütunlarda tek sütun yeterlidir (drop="if_binary")
        ("kategorik", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                    sparse_output=False), kategorik),
    ], verbose_feature_names_out=False)


def lasso_secici():
    """L1 (Lasso) cezası, katkısı az olan özniteliklerin katsayısını 0 yapar."""
    return SelectFromModel(LinearSVC(
        C=0.01, penalty="l1", dual=False, max_iter=5000, random_state=RANDOM_STATE))


def pipeline_olustur(model, sayisal, kategorik):
    return Pipeline([
        ("on_isleme", on_isleyici_olustur(sayisal, kategorik)),
        ("secim", lasso_secici()),
        ("model", model),
    ])


def encoding_ve_secim_incele(X_train, y_train, sayisal, kategorik):
    baslik("SORU 6-8 | ENCODING VE ÖLÇEKLEME")
    on_isleme = on_isleyici_olustur(sayisal, kategorik)
    donusmus = pd.DataFrame(on_isleme.fit_transform(X_train),
                            columns=on_isleme.get_feature_names_out())
    print(f"Sayısal değişkenler ({len(sayisal)}): {sayisal}")
    print(f"Kategorik değişkenler ({len(kategorik)}): {kategorik}")
    print(f"One-Hot Encoding sonrası sütun: {X_train.shape[1]} -> {donusmus.shape[1]}")
    print("\nÖlçekleme sonrası ortalama ve standart sapma:")
    print(donusmus[sayisal].agg(["mean", "std"]).round(2))
    print("Ölçekleme özellikle Logistic Regression, KNN ve SVM için gereklidir;")
    print("ağaç tabanlı modelleri etkilemez, zarar da vermez.")

    baslik("SORU 10 | ÖZNİTELİK SEÇİMİ (korelasyon analizi + Lasso tabanlı seçim)")
    veri = X_train[sayisal].assign(Churn=y_train)
    kor = veri.corr()
    print("Sayısal değişkenlerin churn ile korelasyonu:")
    print(kor[HEDEF].drop(HEDEF).sort_values().round(3).to_string())
    print(f"tenure - TotalCharges korelasyonu: {kor.loc['tenure', 'TotalCharges']:.2f} "
          "(birbirine yakın bilgi taşıyorlar)")

    fig, ax = plt.subplots(figsize=(6.8, 5.6))
    harita = LinearSegmentedColormap.from_list("kor", [MAVI, "#f0efec", KIRMIZI])
    resim = ax.imshow(kor, cmap=harita, vmin=-1, vmax=1)
    ax.set_xticks(range(len(kor)), kor.columns, rotation=40, ha="right")
    ax.set_yticks(range(len(kor)), kor.columns)
    for i in range(len(kor)):
        for j in range(len(kor)):
            r = kor.iloc[i, j]
            ax.text(j, i, f"{r:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(r) > 0.7 else "black")
    ax.set_title("Sayısal değişkenler arası korelasyon")
    fig.colorbar(resim, ax=ax, shrink=0.8)
    grafik_kaydet(fig, "02_korelasyon.png")

    secici = lasso_secici().fit(donusmus, y_train)
    maske = secici.get_support()
    print(f"\nLasso tabanlı seçim: {len(maske)} sütundan {maske.sum()} tanesi seçildi.")
    print("Seçilen :", list(donusmus.columns[maske]))
    print("Elenen  :", list(donusmus.columns[~maske]))


# --------------------------------------------------------------------------
# Soru 12-13: Model eğitimi ve karşılaştırma
# --------------------------------------------------------------------------
def olasilik_skoru(model, X):
    """ROC-AUC için sürekli skor döndürür (SVC'de decision_function kullanılır)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def metrikleri_hesapla(model, X, y):
    tahmin = model.predict(X)
    return {
        "Accuracy": accuracy_score(y, tahmin),
        "Precision": precision_score(y, tahmin, zero_division=0),
        "Recall": recall_score(y, tahmin),
        "F1": f1_score(y, tahmin),
        "ROC-AUC": roc_auc_score(y, olasilik_skoru(model, X)),
    }


def aday_modeller():
    """Model adı -> (model, hiperparametre ızgarası).

    class_weight="balanced": az sayıdaki churn sınıfına daha fazla ağırlık verir.
    KNN bu parametreyi desteklemez.
    """
    ortak = {"class_weight": "balanced", "random_state": RANDOM_STATE}
    return {
        "Logistic Regression": (
            LogisticRegression(max_iter=2000, **ortak),
            {"model__C": [0.01, 0.1, 1, 10],
             "secim__estimator__C": [0.005, 0.01, 0.05, 0.1]}),
        "KNN": (
            KNeighborsClassifier(n_neighbors=15),
            {"model__n_neighbors": [15, 31, 51, 75],
             "model__weights": ["uniform", "distance"]}),
        "Decision Tree": (
            DecisionTreeClassifier(max_depth=6, **ortak),
            {"model__max_depth": [3, 5, 7, 9],
             "model__min_samples_leaf": [1, 20, 50]}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, min_samples_leaf=5, **ortak),
            {"model__max_depth": [6, 10, None],
             "model__min_samples_leaf": [2, 5, 15],
             "model__max_features": ["sqrt", 0.5]}),
        "SVM (RBF)": (
            SVC(**ortak),
            {"model__C": [0.1, 1, 10], "model__gamma": ["scale", 0.01, 0.1]}),
    }


def modelleri_karsilastir(X_train, y_train, X_val, y_val, sayisal, kategorik, cv):
    baslik("SORU 12-13 | MODEL EĞİTİMİ, ÇAPRAZ DOĞRULAMA VE VALIDATION KARŞILAŞTIRMASI")
    modeller = {"Baz model (hep 'No')": (DummyClassifier(strategy="most_frequent"), {})}
    modeller.update(aday_modeller())

    satirlar = []
    for ad, (model, _) in modeller.items():
        hat = pipeline_olustur(model, sayisal, kategorik)
        # 5 katlı çapraz doğrulama: sonucun tek bir bölünmeye bağlı olmadığını görmek için
        skor = cross_validate(hat, X_train, y_train, cv=cv, scoring=["f1", "roc_auc"])
        hat.fit(X_train, y_train)
        satirlar.append({
            "Model": ad,
            **metrikleri_hesapla(hat, X_val, y_val),
            "CV F1": skor["test_f1"].mean(),
            "CV ROC-AUC": skor["test_roc_auc"].mean(),
            "CV AUC std": skor["test_roc_auc"].std(),
            "Train F1": f1_score(y_train, hat.predict(X_train)),
        })
    tablo = pd.DataFrame(satirlar).set_index("Model").sort_values(
        "ROC-AUC", ascending=False)
    print("(Accuracy ... ROC-AUC sütunları validation kümesine aittir)")
    print(tablo.round(3).to_string())
    tablo.round(4).to_csv(CIKTI_KLASORU / "model_karsilastirma.csv")

    print("\nSeçim ölçütü validation ROC-AUC'dir: karar eşiğinden bağımsızdır ve sınıf "
          "ağırlığı\nkullanabilen modellerle KNN'i daha adil karşılaştırır.")
    en_iyi = tablo.index[0]
    print(f"Seçilen model: {en_iyi}")

    # Grafik: validation ROC-AUC ve F1
    cizim = tablo.drop(index="Baz model (hep 'No')").iloc[::-1]
    fig, eksenler = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, metrik in zip(eksenler, ["ROC-AUC", "F1"]):
        renkler = [MAVI if ad == en_iyi else GRI for ad in cizim.index]
        cubuklar = ax.barh(cizim.index, cizim[metrik], color=renkler, height=0.55)
        ax.bar_label(cubuklar, fmt="%.3f", padding=3)
        ax.set_xlim(0, 1)
        ax.set_title(f"Validation {metrik}")
        eksen_sadelestir(ax)
    grafik_kaydet(fig, "03_model_karsilastirma.png")
    return en_iyi, tablo


# --------------------------------------------------------------------------
# Soru 14: Hiperparametre ayarlama
# --------------------------------------------------------------------------
def hiperparametre_ayarla(ad, tablo, X_train, y_train, X_val, y_val,
                          sayisal, kategorik, cv):
    baslik(f"SORU 14 | HİPERPARAMETRE AYARLAMA (Grid Search) - {ad}")
    model, izgara = aday_modeller()[ad]
    arama = GridSearchCV(pipeline_olustur(model, sayisal, kategorik), izgara,
                         scoring="roc_auc", cv=cv, n_jobs=-1)
    arama.fit(X_train, y_train)

    print("Denenen değerler      :", izgara)
    print("En iyi parametreler   :", arama.best_params_)
    print(f"En iyi CV ROC-AUC     : {arama.best_score_:.4f} "
          f"(ayarlamadan önce {tablo.loc[ad, 'CV ROC-AUC']:.4f})")

    yeni = metrikleri_hesapla(arama.best_estimator_, X_val, y_val)
    karsilastirma = pd.DataFrame(
        {"Önce": tablo.loc[ad, list(yeni)], "Sonra": pd.Series(yeni)})
    print("\nValidation sonuçları (ayarlama öncesi / sonrası):")
    print(karsilastirma.astype(float).round(4))
    return arama.best_estimator_


# --------------------------------------------------------------------------
# Soru 15: Test değerlendirmesi
# --------------------------------------------------------------------------
def testte_degerlendir(model, X_test, y_test):
    baslik("SORU 15 | TEST VERİSİ ÜZERİNDE SON DEĞERLENDİRME")
    metrikler = metrikleri_hesapla(model, X_test, y_test)
    for ad, deger in metrikler.items():
        print(f"{ad:<10}: {deger:.4f}")

    tahmin = model.predict(X_test)
    cm = confusion_matrix(y_test, tahmin)
    print("\nConfusion matrix:")
    print(pd.DataFrame(cm, index=["Gerçek: Kaldı", "Gerçek: Ayrıldı"],
                       columns=["Tahmin: Kaldı", "Tahmin: Ayrıldı"]))
    print("\nSınıf bazında rapor:\n",
          classification_report(y_test, tahmin, target_names=["Kaldı", "Ayrıldı"]))
    pd.Series(metrikler, name="Test").round(4).to_csv(
        CIKTI_KLASORU / "test_metrikleri.csv", index_label="Metrik")

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.3)
    for (i, j), n in np.ndenumerate(cm):
        ax.text(j, i, str(n), ha="center", va="center", fontsize=15,
                color="white" if n > cm.max() * 0.7 else "black")
    ax.set_xticks([0, 1], ["Kaldı", "Ayrıldı"])
    ax.set_yticks([0, 1], ["Kaldı", "Ayrıldı"])
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title("Confusion matrix (test)")
    grafik_kaydet(fig, "04_confusion_matrix.png")
    return metrikler, cm


# --------------------------------------------------------------------------
# Soru 17 (Bonus): Açıklanabilirlik
# --------------------------------------------------------------------------
def modeli_acikla(model, X_test, y_test):
    baslik("SORU 17 (BONUS) | AÇIKLANABİLİRLİK")
    # Permutation importance: bir sütun karıştırılınca ROC-AUC ne kadar düşüyor?
    sonuc = permutation_importance(model, X_test, y_test, scoring="roc_auc",
                                   n_repeats=20, random_state=RANDOM_STATE)
    onem = pd.Series(sonuc.importances_mean, index=X_test.columns).sort_values(
        ascending=False)
    print("Permutation importance (karıştırılınca ROC-AUC düşüşü) - ilk 10:")
    print(onem.head(10).round(4).to_string())

    # Seçilen modelin kendi katsayıları / önem değerleri
    adlar = model.named_steps["on_isleme"].get_feature_names_out()
    adlar = adlar[model.named_steps["secim"].get_support()]
    tahminci = model.named_steps["model"]
    if hasattr(tahminci, "coef_"):
        katsayi = pd.Series(tahminci.coef_[0], index=adlar).sort_values()
        print("\nModel katsayıları (+ churn riskini artırır, - azaltır):")
        print(pd.DataFrame({"katsayi": katsayi, "odds_orani": np.exp(katsayi)})
              .round(3).to_string())
    elif hasattr(tahminci, "feature_importances_"):
        katsayi = pd.Series(tahminci.feature_importances_, index=adlar).sort_values()
        print("\nModelin feature importance değerleri:\n",
              katsayi[::-1].round(3).to_string())
    else:
        katsayi = None

    grafikler = [(onem.head(10)[::-1], "Permutation importance (ROC-AUC düşüşü)")]
    if katsayi is not None:
        secilen = katsayi[katsayi.abs().sort_values().index[-12:]].sort_values()
        grafikler.append((secilen, "Model katsayıları (kırmızı: riski artırır)"
                          if hasattr(tahminci, "coef_") else "Feature importance"))
    fig, eksenler = plt.subplots(1, len(grafikler), figsize=(6.5 * len(grafikler), 4.6),
                                 squeeze=False)
    for k, (ax, (seri, ad)) in enumerate(zip(eksenler[0], grafikler)):
        isaretli = k == 1 and hasattr(tahminci, "coef_")
        renk = [KIRMIZI if isaretli and v > 0 else MAVI for v in seri]
        ax.barh(seri.index, seri.values, color=renk, height=0.6)
        ax.axvline(0, color="#52514e", linewidth=0.8)
        ax.set_title(ad)
        eksen_sadelestir(ax)
    grafik_kaydet(fig, "05_aciklanabilirlik.png")
    return onem


# --------------------------------------------------------------------------
# Soru 16: Sonuç yorumu
# --------------------------------------------------------------------------
def sonucu_yorumla(ad, tablo, metrikler, cm, onem):
    baslik("SORU 16 | SONUÇ YORUMU")
    ikinci = tablo.index[1]
    fark = tablo["ROC-AUC"].iloc[0] - tablo["ROC-AUC"].iloc[1]
    (tn, fp), (fn, tp) = cm
    print(f"""\
1) En iyi model: {ad} (validation ROC-AUC {tablo.loc[ad, 'ROC-AUC']:.3f}).
   İkinci sıradaki {ikinci} ile fark yalnızca {fark:.3f}; çapraz doğrulamadaki
   standart sapma ise {tablo.loc[ad, 'CV AUC std']:.3f}.
2) Test sonucu: gerçekten ayrılan {tp + fn} müşterinin {tp} tanesi yakalandı
   (recall {metrikler['Recall']:.2f}). Karşılığında kalacak {tn + fp} müşteriden {fp} tanesine
   yanlış alarm verildi (precision {metrikler['Precision']:.2f}).
3) Accuracy {metrikler['Accuracy']:.3f}; herkese "kalır" diyen baz model {(tn + fp) / cm.sum():.3f} alırdı,
   ama tek bir ayrılan müşteriyi bile bulamazdı. Bu yüzden F1 ({metrikler['F1']:.3f}) ve
   ROC-AUC ({metrikler['ROC-AUC']:.3f}) daha anlamlıdır.
4) Öne çıkan değişkenler: {', '.join(onem.index[:4])}.
5) Sınırlılıklar:
   - Veri tek bir şirkete ve tek bir döneme aittir; başka şirketlere genellenemeyebilir.
   - Müşteri memnuniyeti, şikâyet ve rakip teklifleri gibi bilgiler veride yoktur.
   - Değişkenlerin önemi nedensellik göstermez, yalnızca ilişki gösterir.
   - tenure ve TotalCharges yüksek korelasyonludur; katsayıları tek başına
     yorumlamak yanıltıcı olabilir.
   - 0.5 karar eşiği iş maliyetine göre (kampanya maliyeti / müşteri kaybı)
     yeniden belirlenebilir.""")


def main():
    CIKTI_KLASORU.mkdir(exist_ok=True)

    df = veriyi_oku_ve_incele()
    df = veriyi_temizle(df)
    df = oznitelik_uret(df)

    X_train, X_val, X_test, y_train, y_val, y_test = veriyi_ayir(df)
    # SeniorCitizen zaten 0/1 olduğu için encoding'e gerek yok ama aykırı değer
    # sınırlamasına da girmemeli; bu yüzden kategorik grupta ele alınır.
    sayisal = ["tenure", "MonthlyCharges", "TotalCharges", "EkHizmetSayisi",
               "UcretDegisimi"]
    kategorik = [s for s in X_train.columns if s not in sayisal]

    kesifsel_analiz(X_train, y_train)
    aykiri_deger_incele(X_train, sayisal)
    encoding_ve_secim_incele(X_train, y_train, sayisal, kategorik)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    en_iyi_ad, tablo = modelleri_karsilastir(
        X_train, y_train, X_val, y_val, sayisal, kategorik, cv)
    en_iyi_model = hiperparametre_ayarla(
        en_iyi_ad, tablo, X_train, y_train, X_val, y_val, sayisal, kategorik, cv)

    # Model ve parametre seçimi bitti: son model train + validation ile eğitilir,
    # test kümesi ilk ve tek kez burada kullanılır.
    en_iyi_model.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    metrikler, cm = testte_degerlendir(en_iyi_model, X_test, y_test)
    onem = modeli_acikla(en_iyi_model, X_test, y_test)
    sonucu_yorumla(en_iyi_ad, tablo, metrikler, cm, onem)
    print(f"\nGrafikler ve tablolar kaydedildi: {CIKTI_KLASORU.name}/")


if __name__ == "__main__":
    main()
