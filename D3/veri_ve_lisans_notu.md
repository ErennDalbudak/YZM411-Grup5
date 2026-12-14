# Veri, model ve lisans notu

## Veri
- **Oxford-IIIT Pet** (37 kedi ve köpek cinsi, 7.393 görüntü). Kaynak: https://www.robots.ox.ac.uk/~vgg/data/pets/ · torchvision: `torchvision.datasets.OxfordIIITPet`. Lisans: **CC BY-SA 4.0**.
- Atıf: O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, "Cats and Dogs", CVPR 2012.
- Kullanılan alt küme: `trainval`'den sınıf başına 60 (45 eğitim / 15 doğrulama), `test`'ten sınıf başına 25 (kontrol); toplam 3.145 görüntü. Seed = 42.
- **Görüntüler depoya yüklenmemiştir.** İndirme adımı: `datasets.OxfordIIITPet(root, download=True)`. Kullanılan görüntü kimlikleri: `ciktilar/gorsel_kimlikleri.json`.

## Modeller ve ağırlıklar (torchvision)
| Model | Ağırlık | Kaynak makale | Lisans |
|---|---|---|---|
| ResNet-18 | `ResNet18_Weights.IMAGENET1K_V1` | He ve diğ., CVPR 2016 | BSD-3-Clause (torchvision) |
| ConvNeXt-Tiny | `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` | Liu ve diğ., CVPR 2022 ("A ConvNet for the 2020s") | BSD-3-Clause (torchvision) |
| ViT-B/16 | `ViT_B_16_Weights.IMAGENET1K_V1` | Dosovitskiy ve diğ., ICLR 2021 | BSD-3-Clause (torchvision) |

Ağırlıklar torchvision model zoo'dan indirilmiştir (ImageNet-1k üzerinde eğitilmiş). torchvision kodu ve ilgili model ağırlıkları açık kaynak olarak BSD-3-Clause lisansı altında dağıtılmaktadır.

## Yazılım ortamı (D3, Google Colab)
Donanım: Tesla T4 · Python 3.13.18 · torch 2.14.1+cu130 · torchvision 0.29.1+cu130 · scikit-learn 1.6.1 · seed 42.
Kullanılan kütüphaneler: PyTorch, torchvision, scikit-learn, NumPy, pandas, Pillow, matplotlib (açık kaynak).
Ortak adımlar (1–5) yerel makinede (NVIDIA RTX 4060 Laptop GPU) çalıştırılmıştır.
