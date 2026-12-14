# Ortak deney tahminleri

**YZM 411 – Grup 5**

## Adım 2

Sabit gövde + lojistik regresyon, 45 görüntü/sınıf ile kontrolde %80'in üzerinde accuracy verecek. Kontrol kümesi dengeli olduğu için macro-F1 accuracy'ye çok yakın olacak.

## Adım 3

İnce ayar (layer4 + fc) sabit gövdeden birkaç puan daha yüksek sonuç verecek. Buna karşılık eğitim süresi birkaç kat daha uzun olacak.

## Adım 4

5 görüntü/sınıfta sabit gövde ince ayardan iyi ya da ona denk olacak. Görüntü sayısı arttıkça iki yöntem de yükselecek ve ince ayarın kazancı belirginleşecek.

## Adım 5

En çok karışan çiftler görünüşü benzer cinsler olacak (ör. American Pit Bull Terrier ile Staffordshire Bull Terrier). İnce ayar bu çiftlerde hatayı azaltacak ama tamamen ayıramayacak.

## Sonraki kontrol

Görüntünün tamamı kare dolguyla verildiğinde merkez kırpmada kesilen bazı hatalı örnekler düzelecek. Nesne küçüldüğü için genel accuracy artmayacak, hafifçe düşebilir.

