# Bireysel not – D3 (Gövde karşılaştırması)

**Ad Soyad / No:** Buğra Pergel / 230212045 · **Grup 5** · YZM 411, 2026–2027 Güz

**Deney:** D3. Tek değişken gövdedir: ResNet-18, ConvNeXt-Tiny ve ViT-B/16 sabit gövde olarak kullanıldı. Başlık (StandardScaler + lojistik regresyon), veri bölmesi (sınıf başına 45 eğitim / 15 doğrulama / 25 kontrol; 1665 / 555 / 925 görüntü), seed (42) ve ölçüm yöntemi her üçünde aynıdır. C yalnız doğrulamada seçildi, kontrolde yalnız rapor edildi. Ön işleme her ağırlığın kendi `weights.transforms()` dönüşümüdür.

**Dosya:** `d3_govde.py` / `Grup5_D3_Colab.ipynb`; çıktılar `ciktilar/d3_govde.csv`, `d3_sonuc_tablosu.csv`, `hata_ornekleri.csv`, `hata_sonrasi_kontrol.csv`, `d3_tum_sonuclar.json`. Donanım: Google Colab, Tesla T4.

**Önceki tahminim (`tahmin.md`, çalıştırmadan önce commit):**
- **Doğruluk / Süre:** ResNet-18: `0,85–0,89` / `12–20 s`; ConvNeXt-Tiny: `0,91–0,95` / `18–28 s`; ViT-B/16: `0,90–0,94` / `35–50 s`.
- **Sıralama:** Doğruluk `ConvNeXt-Tiny > ViT-B/16 > ResNet-18` (%75 güven); süre `ResNet-18 < ConvNeXt-Tiny < ViT-B/16` (%90 güven).
- **Hata düzeltme (ResNet-18 hataları üzerinde):** ConvNeXt-Tiny `%55–%70`, ViT-B/16 `%50–%65`.
- **Gerekçe:** ImageNet-1k üzerinde daha yüksek temsil gücüne ve daha geniş özellik boyutuna (768) sahip olan ConvNeXt-Tiny ile ViT-B/16'nın, sabit gövdeyle doğrusal sınıflandırmada birbirine görsel olarak çok benzeyen kedi ve köpek cinslerini ResNet-18'e kıyasla daha başarılı ayırması beklenir. Buna karşılık mimari karmaşıklık ve özellikle ViT-B/16'nın yüksek parametre sayısı ile öz-dikkat (self-attention) maliyeti, Tesla T4 üzerinde 3.145 görüntülük özellik çıkarma süresini ResNet-18'den ConvNeXt-Tiny ve ViT-B/16'ya doğru belirgin biçimde artıracaktır.

**Ölçülen sonuç (kontrol kümesi):**

| Gövde | Doğruluk | Macro-F1 | Özellik çıkarma süresi |
|---|---|---|---|
| ResNet-18 (512-b, C=0,001) | 0,876 | 0,872 | 15,1 s (4,8 ms/görüntü) |
| ConvNeXt-Tiny (768-b, C=0,1) | 0,937 | 0,938 | 22,2 s (7,1 ms/görüntü) |
| ViT-B/16 (768-b, C=10) | 0,914 | 0,914 | 42,9 s (13,7 ms/görüntü) |

**Açıklama:** Doğruluk sırası ConvNeXt-Tiny > ViT-B/16 > ResNet-18, süre sırası ise tersine ResNet-18 < ConvNeXt-Tiny < ViT-B/16 oldu. ResNet-18 ile ConvNeXt arasındaki yaklaşık 6 puanlık fark, 925 görüntülük kontrol kümesinin belirsizliğinin (yaklaşık ±2 puan) üstündedir. ConvNeXt ile ViT arasındaki 2,4 puan (yaklaşık 22 görüntü) küçük bir farktır; bunu kesin üstünlük olarak yorumlamıyorum. Olası açıklama (bu deneyde ayrıca sınanmadı): torchvision'ın ImageNet doğruluğu daha yüksek olan ağırlıklarının (ConvNeXt-Tiny ve ViT-B/16, ResNet-18'den yüksek) özellikleri bu 37 sınıflı işe de daha iyi aktarılmış olabilir; süre farkı ise model boyutu ve işlem miktarıyla uyumludur. Süreler ön işlemeyi (PIL ile boyutlandırma) de içerir ve tek ölçümdür.

**Hata incelemesi:** `american_pit_bull_terrier_196.jpg` (gerçek: American Pit Bull Terrier) ResNet-18 tarafından Staffordshire Bull Terrier olarak, `Russian_Blue_258.jpg` (gerçek: Russian Blue) ResNet-18 ve ViT tarafından Bombay olarak tahmin edildi. İkisi de görsel olarak birbirine çok benzeyen cins çiftleri (koyu gri/siyah tüylü kedi cinsleri; birbirine çok benzeyen terrier cinsleri). Olası neden bu benzerliğin ResNet-18 özelliklerinde yeterince ayrışmamasıdır; ConvNeXt-Tiny gibi daha güçlü bir gövdenin hatayı azaltabileceğini düşünüyorum.

**Sonraki kontrol:** ResNet-18'in 115 kontrol hatasının 73'ü (%63,5) ConvNeXt-Tiny ile, 69'u (%60,0) ViT-B/16 ile doğru tahmin edildi. Yani daha güçlü gövde hataların çoğunu düzeltiyor, hepsini değil.

**Sınırlılıklar:** Tek seed ve tek çalıştırma; C ızgarası sınırlı (ResNet-18'de seçilen C ızgaranın en küçük değeri); süreler çalıştırmalar arasında dalgalanabilir; D3 Colab T4'te, ortak adımlar yerel RTX 4060'ta ölçüldüğü için süreler donanımlar arası karşılaştırılmamalıdır.
