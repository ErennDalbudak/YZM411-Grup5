# D4 (veri artırma): sonuç tablosu

Geliştirme = doğrulama kümesi (555 görüntü), Kontrol = 925 görüntü. Seed 411. Tahmin sütunu kısaltmadır; tam metin tahmin dosyasındadır.

| Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme | Kontrol | Not |
|---|---|---|---|---|---|---|
| D4 | İnce ayar; artırma yok (merkez kırpma) | Accuracy / macro-F1 | Karşılaştırma tabanı | 0,895 / 0,894 | 0,863 / 0,861 | 37,5 sn; Adım 3 ile aynı çalıştırma |
| D4 | İnce ayar; yatay çevirme p=0,5 | Accuracy / macro-F1 | En fazla ~1 puan artış | 0,890 / 0,888 | 0,864 / 0,860 | 35,3 sn; +0,11 puan |
| D4 | İnce ayar; çevirme + rastgele kırpma | Accuracy / macro-F1 | En yüksek sonuç; fark ≤2 puan | 0,886 / 0,886 | 0,848 / 0,844 | 37,2 sn; −1,51 puan, tahmin tutmadı |
