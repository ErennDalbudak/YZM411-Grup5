# Tahminler – D3 (Gövde karşılaştırması, seed 42)

**Hazırlanma:** 14.12.2026

## 1 ve 2) Model bazlı doğruluk ve süre tahminleri

| Model | Özellik boyutu | Kontrol doğruluğu tahmini | Özellik çıkarma süresi (3.145 görüntü, T4) |
|---|---|---|---|
| ResNet-18 | 512 | 0,85–0,89 | 12–20 s |
| ConvNeXt-Tiny | 768 | 0,91–0,95 | 18–28 s |
| ViT-B/16 | 768 | 0,90–0,94 | 35–50 s |

## 3) Sıralama tahminleri ve güven yüzdeleri

| Ölçüt | Beklenen sıralama | Güven |
|---|---|---|
| Kontrol doğruluğu (yüksekten düşüğe) | ConvNeXt-Tiny > ViT-B/16 > ResNet-18 | %75 |
| Özellik çıkarma süresi (hızlıdan yavaşa) | ResNet-18 < ConvNeXt-Tiny < ViT-B/16 | %90 |

## 4) Hata düzeltme tahmini (ResNet-18'in kontrol hataları üzerinde)

| Model | ResNet-18 hatalarını doğru tahmin etme oranı |
|---|---|
| ConvNeXt-Tiny | %55–%70 |
| ViT-B/16 | %50–%65 |

## 5) Gerekçe
ImageNet-1k üzerinde daha yüksek temsil gücüne ve daha geniş özellik boyutuna (768) sahip olan ConvNeXt-Tiny ile ViT-B/16'nın, sabit gövdeyle doğrusal sınıflandırmada birbirine görsel olarak çok benzeyen kedi ve köpek cinslerini ResNet-18'e kıyasla daha başarılı ayırması beklenir. Buna karşılık mimari karmaşıklık ve özellikle ViT-B/16'nın yüksek parametre sayısı ile öz-dikkat (self-attention) maliyeti, Tesla T4 üzerinde 3.145 görüntülük özellik çıkarma süresini ResNet-18'den ConvNeXt-Tiny ve ViT-B/16'ya doğru belirgin biçimde artıracaktır.