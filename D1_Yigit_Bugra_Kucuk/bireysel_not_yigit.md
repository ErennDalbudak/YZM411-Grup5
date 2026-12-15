# Bireysel Deney Notu — Yiğit Buğra Küçük (Grup 5 - D1)

* **Çalıştırılan Deney ve Dosya:** Grup 5 Tek Değişkenli Deney **D1 (Açılan Katmanlar: `yalnız fc`, `layer4 + fc`, `layer3 + layer4 + fc`)**; kod dosyası: `grup5_d1_deneyi.py`, çalıştırılmış defter: `D1_Yigit_Deney_Defteri.ipynb`, görüntü kimlik listesi: `secilen_goruntuler.json`.
* **İşlem Öncesi Tahmin (Commit: `9e26e08`):** Eğitilebilir katman sayısı arttıkça (`yalnız fc`'den `layer3+layer4+fc`'ye geçildikçe) model ince ayrımlı 37 kedi/köpek cinsine özgü dokuları daha iyi öğreneceği için doğruluk ve macro-F1 değerlerinin artacağını, ancak geri yayılım hesaplaması büyüdüğü için eğitim süresinin uzayacağını tahmin ettim. Bununla birlikte sınıf başına 45 eğitim görüntüsü sınırlı olduğundan, `layer3`'ün de açılmasının hafif bir aşırı öğrenme (overfitting) riski oluşturarak `layer4+fc`'ye kıyasla kontrol kazancını sınırlayabileceğini öngördüm.
* **Kayıt Biçimi ve Ölçülen Sonuçlar:**
  * **Girdi:** `224x224` RGB görüntüler (sınıf başına 45 eğitim / 15 doğrulama / 25 kontrol; `seed=42`).
  * **Model ve Parametreler:** `ResNet-18` (`IMAGENET1K_V1`), doğrulama kümesinde seçilip dondurulan ayarlar `AdamW (lr=0.0003, weight_decay=1e-4)`, `epochs=5`, `batch_size=32`.
  * **Donanım:** NVIDIA Tesla T4 GPU (`PyTorch 2.14.1+cu130`).
  * **Çıktılar:**
    * `yalnız fc` (18.981 parametre): Geliştirme Acc/Macro-F1 = `0.7766 / 0.7709` | Kontrol Acc/Macro-F1 = `0.7903 / 0.7863` | Süre = `42.19 sn`
    * `layer4 + fc` (8.412.709 parametre): Geliştirme Acc/Macro-F1 = `0.8505 / 0.8486` | Kontrol Acc/Macro-F1 = `0.8476 / 0.8453` | Süre = `42.37 sn`
    * `layer3 + layer4 + fc` (10.512.421 parametre): Geliştirme Acc/Macro-F1 = `0.8559 / 0.8547` | Kontrol Acc/Macro-F1 = `0.8476 / 0.8441` | Süre = `42.76 sn`
* **Açıklama:** Yalnız doğrusal başlık (`fc`) eğitildiğinde ImageNet öznitelikleri sabit kaldığı için 37 ince ayrımlı cins arasındaki farklar yeterince yakalanamamış ve kontrol doğruluğu %79.03'te kalmıştır. Son konvolüsyon bloğu (`layer4`) açıldığında yüksek seviyeli anlamsal öznitelikler hayvan cinslerine uyarlanmış ve kontrol doğruluğu **%84.76**'ya yükselmiştir. `layer3` de açıldığında eğitilebilir parametre sayısı 10.5 milyona çıkmış, geliştirme doğruluğu %85.59'a yükselse de kontrol doğruluğu %84.76'da sabit kalmış ve macro-F1 hafif gerilemiştir (`0.8453 → 0.8441`). Bu durum 45 örnek/sınıf ölçeğinde `layer3` açılımının genelleme kazancı sağlamadığını gösterir. Tesla T4 GPU üzerinde veri okuma süresi baskın olduğu için üç koşulun toplam süresi ~42.2–42.8 sn aralığında yakın seyretmiştir.
* **Sonraki Kontrol:** `layer3 + layer4 + fc` koşulunda yaşanan hafif aşırı öğrenmeyi azaltmak için tüm katmanlara tek bir `lr=0.0003` vermek yerine katman bazlı farklı öğrenme hızı (`layer3` için `3e-5`, `layer4` için `1e-4`, `fc` için `3e-4`) uygulanması kontrol kümesi başarımını artırabilir.

---

### Yapay Zekâ Beyanı
* **Araç Adı:** Gemini
* **Kullanım Amacı:** Ödev yönergesinin analizi, D1 tek değişkenli deney kodunun yapılandırılması ve sonuç tablosu/bireysel not formatının düzenlenmesi.
* **Etkilediği Dosya:** `grup5_d1_deneyi.py`, `D1_Yigit_Deney_Defteri.ipynb`, `sonuc_tablosu.md`, `bireysel_not_yigit.md`
* **Doğrulama Yöntemi:** Kod Google Colab Tesla T4 GPU ortamında `OxfordIIITPet` veri setiyle uçtan uca çalıştırılmış, katman dondurma (`requires_grad`) sayıları, doğrulama/kontrol ayrımları ve metrik çıktıları bizzat doğrulanmıştır.