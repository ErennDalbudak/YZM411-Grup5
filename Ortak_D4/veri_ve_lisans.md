# Veri, model, kaynak ve lisans
- Veri: Oxford-IIIT Pet Dataset (Parkhi ve ark., CVPR 2012), https://www.robots.ox.ac.uk/~vgg/data/pets/
  Lisans: CC BY-SA 4.0. İndirme: torchvision.datasets.OxfordIIITPet(download=True).
  Görüntüler depoda yoktur; kullanılan kimlikler kimlik_listesi.csv dosyasındadır.
- Model: ResNet-18 (He ve ark., 2016), torchvision 0.29.1+cu130 ResNet18_Weights.IMAGENET1K_V1 (sha256 f37072fd47e8)
  Ağırlık adresi: https://download.pytorch.org/models/resnet18-f37072fd.pth
  Lisans: torchvision kütüphanesi BSD-3-Clause. Ağırlıklar ImageNet-1k üzerinde eğitilmiştir;
  ImageNet verisinin kullanım koşulları (ticari olmayan araştırma/eğitim) ayrıca geçerlidir.
- Kütüphaneler: {'python': '3.13.18', 'torch': '2.14.1+cu130', 'torchvision': '0.29.1+cu130', 'scikit-learn': '1.6.1'}
