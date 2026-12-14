# YZM 411 - Grup 5 Sonuç Tablosu (D1 Deneyi Bölümü)

| Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme | Kontrol | Not |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| D1-1 | ResNet-18 (`IMAGENET1K_V1`), yalnız `fc`, `lr=0.0003`, `ep=5`, `224x224`, `seed=42` | Accuracy / Macro-F1 / Süre | En düşük doğruluk, en kısa eğitim süresi | 0.7766 / 0.7709 | 0.7903 / 0.7863 | Eğ. Param: 18.981; Süre: 42.19 sn; Tesla T4 GPU |
| D1-2 | ResNet-18 (`IMAGENET1K_V1`), `layer4 + fc`, `lr=0.0003`, `ep=5`, `224x224`, `seed=42` | Accuracy / Macro-F1 / Süre | Dengeli yüksek doğruluk ve orta eğitim süresi | 0.8505 / 0.8486 | 0.8476 / 0.8453 | Referans ince ayar; Eğ. Param: 8.412.709; Süre: 42.37 sn; Tesla T4 |
| D1-3 | ResNet-18 (`IMAGENET1K_V1`), `layer3 + layer4 + fc`, `lr=0.0003`, `ep=5`, `224x224`, `seed=42` | Accuracy / Macro-F1 / Süre | Kapasite artışı nedeniyle hafif aşırı öğrenme riski | 0.8559 / 0.8547 | 0.8476 / 0.8441 | Eğ. Param: 10.512.421; Süre: 42.76 sn; Tesla T4 (Kontrolde ek kazanç yok) |