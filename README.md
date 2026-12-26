# Telco Müşteri Kaybı (Churn) Tahmini

Türkiye Yapay Zeka Akademisi - Makine Öğrenmesi Final Ödevi

## Projenin Amacı

Bir telekom şirketinin müşteri bilgilerinden hangi müşterilerin şirketten ayrılacağını tahmin etmek. Böylece şirket, riskli müşterilere ayrılmadan önce ulaşabilir.

**Problem türü:** İkili sınıflandırma (`Churn`: Yes = ayrıldı, No = kaldı)

## Veri Seti

- **Kaynak:** IBM'in örnek veri seti *Telco Customer Churn* ([GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d)). Dosya `data/telco_churn.csv` olarak repoya eklidir.
- **Boyut:** 7043 satır, 21 sütun
- **İçerik:** demografik bilgiler, abonelik süresi, alınan hizmetler, sözleşme ve ödeme türü, ücretler
- **Hedef dağılımı:** %73,5 kaldı, %26,5 ayrıldı (dengesiz)

## Nasıl Çalıştırılır?

```bash
pip install -r requirements.txt
python churn_tahmini.py
```

Çalışması yaklaşık yarım dakika sürer. Grafikler ve tablolar `outputs/` klasörüne kaydedilir. Örnek konsol çıktısı: [`outputs/konsol_ciktisi.txt`](outputs/konsol_ciktisi.txt)

## Proje Yapısı

```
├── churn_tahmini.py      # Tüm adımlar (soru numaralarıyla bölümlenmiş)
├── data/telco_churn.csv  # Veri seti
├── outputs/              # Grafikler, metrik tabloları, konsol çıktısı
├── requirements.txt
└── README.md
```

## Uygulanan Adımlar

| Adım | Yapılan işlem |
|---|---|
| Eksik değer | `TotalCharges` içindeki 11 gizli boşluk bulundu. Hepsi yeni abone (`tenure = 0`) olduğu için 0 ile dolduruldu. |
| Encoding | One-Hot Encoding |
| Aykırı değer | IQR ile incelendi, satır silmek yerine sınırlandırma (capping) uygulandı |
| Ölçekleme | StandardScaler |
| Yeni öznitelikler | `EkHizmetSayisi`, `UcretDegisimi`, `AbonelikGrubu`, `OtomatikOdeme` |
| Öznitelik seçimi | Korelasyon analizi + Lasso (L1) tabanlı seçim |
| Veri ayrımı | %60 train, %20 validation, %20 test (stratify) |
| Doğrulama | 5 katlı StratifiedKFold |
| Hiperparametre | GridSearchCV |

Aykırı değer sınırları, ölçekleme, encoding ve öznitelik seçimi `Pipeline` içindedir. Bu sayede validation ve test verisinden modele bilgi sızmaz.

## Sonuçlar

### Validation karşılaştırması

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | 0.746 | 0.514 | 0.791 | 0.623 | **0.838** |
| Random Forest | 0.753 | 0.524 | 0.770 | 0.623 | 0.833 |
| KNN | 0.785 | 0.609 | 0.529 | 0.567 | 0.816 |
| Decision Tree | 0.729 | 0.493 | 0.805 | 0.612 | 0.816 |
| SVM (RBF) | 0.742 | 0.509 | 0.770 | 0.613 | 0.812 |
| Baz model (hep "No") | 0.735 | 0.000 | 0.000 | 0.000 | 0.500 |

![Model karşılaştırması](outputs/03_model_karsilastirma.png)

### Hiperparametre ayarlama

En iyi değerler: `C = 1`, Lasso seçici `C = 0.05`. Çapraz doğrulama ROC-AUC değeri 0.846'dan 0.848'e çıktı. Validation sonucu ise neredeyse aynı kaldı; yani ayarlamanın katkısı çok küçük.

### Test performansı

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.735 | 0.501 | 0.789 | 0.613 | 0.843 |

![Confusion matrix](outputs/04_confusion_matrix.png)

## Sonuç Yorumu

- **En iyi model Logistic Regression oldu**, ancak Random Forest ile farkı (0.005) çapraz doğrulamadaki standart sapmadan (0.013) küçüktür. İki model pratikte eşdeğerdir; Logistic Regression ayrıca daha kolay yorumlanır.
- **Model, ayrılan 374 müşterinin 295'ini yakaladı.** Karşılığında kalacak 294 müşteriye de yanlış alarm verdi.
- **Accuracy tek başına yanıltıcıdır.** Hiçbir şey öğrenmeyen baz model de 0.735 accuracy alır, ama ayrılan tek bir müşteriyi bile bulamaz.
- **Öne çıkan değişkenler:** abonelik süresi, aylık ücret ve sözleşme türü. Aylık sözleşmelilerde churn oranı %43, iki yıllıklarda %2,5'tir.
- **Türetilen özniteliklerden** `AbonelikGrubu` sınırlı katkı sağladı; `UcretDegisimi` ise neredeyse hiç katkı sağlamadı.

![Açıklanabilirlik](outputs/05_aciklanabilirlik.png)

### Sınırlılıklar

- Veri tek bir şirkete ve tek bir döneme aittir.
- Müşteri memnuniyeti, şikâyet ve rakip teklifleri gibi bilgiler yoktur.
- Değişkenlerin önemi ilişki gösterir, nedensellik göstermez.
- `tenure` ile `TotalCharges` arasında yüksek korelasyon (0.83) vardır; katsayılar tek başına yorumlanmamalıdır.
- 0.5 karar eşiği, kampanya maliyeti ve müşteri kaybı maliyetine göre yeniden belirlenebilir.
