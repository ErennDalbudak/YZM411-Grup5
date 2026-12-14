# Ortak kısım: sonuç tablosu

Geliştirme = doğrulama kümesi (555 görüntü), Kontrol = 925 görüntü. Seed 411. Tahmin sütunu kısaltmadır; tam metin tahmin dosyasındadır.

| Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme | Kontrol | Not |
|---|---|---|---|---|---|---|
| 2 | ResNet-18 sabit gövde + lojistik regresyon; C=0,1; n=45 | Accuracy / macro-F1 | %80 üstü; F1 ≈ accuracy | 0,903 / 0,903 | 0,879 / 0,876 | 11,5 sn (T4); tahmin tuttu |
| 3 | İnce ayar layer4+fc; lr=3e-4, epoch=4; n=45 | Accuracy / macro-F1 | Sabitten birkaç puan yüksek, birkaç kat yavaş | 0,895 / 0,894 | 0,863 / 0,861 | 37,5 sn; accuracy tahmini tutmadı (−1,62 puan), süre tahmini tuttu |
| 4 | Sabit gövde; n=5 | Accuracy / macro-F1 | İnce ayara göre iyi ya da denk | 0,843 / 0,841 | 0,824 / 0,819 | 2,6 sn |
| 4 | İnce ayar; n=5 | Accuracy / macro-F1 | Sabitten düşük ya da denk | 0,679 / 0,671 | 0,622 / 0,613 | 4,7 sn |
| 4 | Sabit gövde; n=15 | Accuracy / macro-F1 | n artınca yükselir | 0,883 / 0,882 | 0,870 / 0,868 | 5,7 sn |
| 4 | İnce ayar; n=15 | Accuracy / macro-F1 | n artınca kazancı belirginleşir | 0,832 / 0,830 | 0,787 / 0,787 | 13,3 sn; sabiti geçmedi |
| 5 | Birman / Ragdoll; n=45 | İki yönlü karışıklık | Benzer cinsler karışır; ince ayar azaltır | - | sabit 9, ince 10 | ince ayar azaltmadı |
| 5 | American Pit Bull / Staffordshire Bull Terrier; n=45 | İki yönlü karışıklık | Benzer cinsler karışır; ince ayar azaltır | - | sabit 10, ince 8 | ince ayar azalttı |
| 5 | Bengal / Egyptian Mau; n=45 | İki yönlü karışıklık | Benzer cinsler karışır; ince ayar azaltır | - | sabit 8, ince 7 | ince ayar az azalttı |
| Sonraki kontrol | İnce ayar; kare dolgulu tam görüntü (tüm küme) | Accuracy / macro-F1 | Bazı hatalar düzelir; genel accuracy hafif düşebilir | 0,859 / 0,859 | 0,817 / 0,817 | −4,54 puan; tanısal, ayar değişmedi |
| Sonraki kontrol | Tam görüntü: Ragdoll_228.jpg | Doğru / yanlış | Bazı hatalar düzelir | - | yanlış (Birman) | düzelmedi |
| Sonraki kontrol | Tam görüntü: american_pit_bull_terrier_9.jpg | Doğru / yanlış | Bazı hatalar düzelir | - | doğru | düzeldi |
