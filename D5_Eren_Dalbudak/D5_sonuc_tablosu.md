# D5 – Çözünürlük deneyi

| Adım | Yöntem ve ayar | Ölçüt | Tahmin | Geliştirme (val) | Kontrol | Not |
|---|---|---|---|---|---|---|
| D5 | Sabit gövde, 128×128, C=0.1 | Accuracy / Macro-F1 | Görüntü çözünürlüğünün 128×128'den 224×224'e çıkarılmasının, hayvan cinslerine ait ayırt edici görsel detayların daha iyi korunmasını sağlayarak hem sabit gövde hem de ince ayar yönteminin doğruluğunu artıracağını tahmin ediyorum. Ancak yüksek çözünürlükte daha fazla piksel işleneceğinden özellik çıkarma ve eğitim sürelerinin uzayacağını düşünüyorum. | 0.8234 / 0.8236 | 0.8227 / 0.8218 | 10.80 sn, GPU: Tesla T4 |
| D5 | Sabit gövde, 224×224, C=0.1 | Accuracy / Macro-F1 | Görüntü çözünürlüğünün 128×128'den 224×224'e çıkarılmasının, hayvan cinslerine ait ayırt edici görsel detayların daha iyi korunmasını sağlayarak hem sabit gövde hem de ince ayar yönteminin doğruluğunu artıracağını tahmin ediyorum. Ancak yüksek çözünürlükte daha fazla piksel işleneceğinden özellik çıkarma ve eğitim sürelerinin uzayacağını düşünüyorum. | 0.9027 / 0.9025 | 0.8789 / 0.8762 | 11.95 sn, GPU: Tesla T4 |
| D5 | İnce ayar, 128×128, layer4+fc, lr=0.0003, epoch=4 | Accuracy / Macro-F1 | Görüntü çözünürlüğünün 128×128'den 224×224'e çıkarılmasının, hayvan cinslerine ait ayırt edici görsel detayların daha iyi korunmasını sağlayarak hem sabit gövde hem de ince ayar yönteminin doğruluğunu artıracağını tahmin ediyorum. Ancak yüksek çözünürlükte daha fazla piksel işleneceğinden özellik çıkarma ve eğitim sürelerinin uzayacağını düşünüyorum. | 0.8216 / 0.8206 | 0.8054 / 0.8049 | 27.26 sn, GPU: Tesla T4 |
| D5 | İnce ayar, 224×224, layer4+fc, lr=0.0003, epoch=4 | Accuracy / Macro-F1 | Görüntü çözünürlüğünün 128×128'den 224×224'e çıkarılmasının, hayvan cinslerine ait ayırt edici görsel detayların daha iyi korunmasını sağlayarak hem sabit gövde hem de ince ayar yönteminin doğruluğunu artıracağını tahmin ediyorum. Ancak yüksek çözünürlükte daha fazla piksel işleneceğinden özellik çıkarma ve eğitim sürelerinin uzayacağını düşünüyorum. | 0.8955 / 0.8943 | 0.8627 / 0.8605 | 37.54 sn, GPU: Tesla T4 |

## Farklar (224 - 128)
- Sabit gövde: accuracy +5.62 yüzde puan, Macro-F1 +5.43 yüzde puan, süre +1.16 sn, süre oranı 1.11×.
- İnce ayar: accuracy +5.73 yüzde puan, Macro-F1 +5.56 yüzde puan, süre +10.29 sn, süre oranı 1.38×.

## Yorum
128×128’den 224×224’e geçildiğinde sabit gövdede kontrol doğruluğu %82,27’den %87,89’a (+5,62 yüzde puan), Macro-F1 %82,18’den %87,62’ye yükseldi. Eğitim özelliklerinin çıkarılması ve lojistik regresyonun eğitilmesi toplam 10,80 saniyeden 11,95 saniyeye çıktı (yuvarlanmamış değerlerle +1,16 sn, %10,73). İnce ayarda doğruluk %80,54’ten %86,27’ye (+5,73 yüzde puan), Macro-F1 %80,49’dan %86,05’e yükseldi; eğitim süresi 27,26 saniyeden 37,54 saniyeye çıktı (+10,29 sn, %37,73). Böylece deney öncesindeki doğruluk ve süre artışı tahmini her iki yöntem için desteklendi. En yüksek doğruluğu veren 224×224 sabit gövde, aynı çözünürlükteki ince ayardan 1,62 yüzde puan daha yüksek doğruluk sağladı ve yaklaşık 25,59 saniye daha kısa sürdü. Bu deney koşullarında en uygun doğruluk/süre dengesi 224×224 sabit gövdedir. Tek seed ve tek süre ölçümü kullanıldığından farkların istatistiksel anlamlılığı veya başka veri setlerine genellenebilirliği gösterilmemiştir.

## Protokol
D4 algoritması ile yeniden üretildi; orijinal CSV yüklenmedi, birebir dosya kontrolü yapılmadı.
Tek seed ve tek ölçüm; küçük farklar kesin üstünlük göstermez. Süreye model indirme, doğrulama ve kontrol dahil değildir.

## Yapay zekâ beyanı
Araç: ChatGPT (OpenAI). Amaç: D4 ortak kodunu D5 çözünürlük deneyine uyarlamak, rapor ve grafik kodu hazırlamak. Etkilenen dosya: grup5_d5_deneyi.ipynb ve üretilen rapor şablonu.
Notebook Google Colab’da Tesla T4 GPU ile çalıştırıldı. Çalıştırılmış çıktı ve üretilen CSV dosyası incelendi: 37 sınıf, 1665 eğitim, 555 doğrulama ve 925 kontrol görüntüsü, sınıf başına 45/15/25 örnek ve 3145 benzersiz görüntü kimliği doğrulandı. Notebook’taki assertion kontrolleri iki giriş boyutunda 512 boyutlu özellik vektörlerini, örnek dondurulmuş ağırlık ve BatchNorm istatistiğinin değişmediğini, etiketlerin iki yöntemde aynı olduğunu ve dört deneyin tamamlandığını denetledi. CSV değerleri notebook çıktılarıyla tutarlıdır; 224×224 doğruluk ve Macro-F1 değerleri D4 ortak notebook’unda raporlanan üç ondalık hassasiyetteki değerlerle uyumludur. D4’ün görüntü seçme algoritması ve seed=411 kullanıldı; özgün D4 CSV dosyası yüklenmediğinden kimliklerin birebir eşleşmesi doğrulanmadı. Bu kontroller mevcut eğitim çıktıları ve dosyalar üzerinden yapıldı, bağımsız yeniden eğitim gerçekleştirilmedi. Sonuç yorumunun hazırlanmasında da ChatGPT kullanıldı.

## Kaynak
Oxford-IIIT Pet: https://www.robots.ox.ac.uk/~vgg/data/pets/ (ders yönergesinde CC BY-SA 4.0). ResNet-18: torchvision IMAGENET1K_V1; torchvision 0.29.1+cu130 ResNet18_Weights.IMAGENET1K_V1 (sha256 f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec)
Ağırlık: https://download.pytorch.org/models/resnet18-f37072fd.pth
Ortak kaynak: YZM411_Grup5_D4_kopyası_2.ipynb.
