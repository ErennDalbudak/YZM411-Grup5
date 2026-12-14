# Veri Kaynağı ve Model Lisans Bilgileri

* **Veri Seti:** Oxford-IIIT Pet Dataset (37 kedi ve köpek cinsi)
  * **Kaynak:** `torchvision.datasets.OxfordIIITPet` (https://www.robots.ox.ac.uk/~vgg/data/pets/)
  * **Lisans:** CC BY-SA 4.0
  * **Depo Kuralı:** Görüntü dosyaları (`data/`) `.gitignore` ile hariç tutulmuş olup depoya yüklenmemiştir; kullanılan sabit `seed=42` bölmesine ait görüntü kimlik listesi `secilen_goruntuler.json` dosyasında paylaşılmıştır.
* **Hazır Model ve Ağırlık:** ResNet-18 (`ResNet18_Weights.IMAGENET1K_V1`)
  * **Kaynak:** PyTorch / `torchvision.models.resnet18`
  * **Lisans:** BSD 3-Clause License (TorchVision)