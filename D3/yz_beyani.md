# Yapay zekâ kullanım beyanı

**Araçlar:** Claude (Anthropic) ve Gemini (Google).

**Kullanım amacı:**
- Deney kodunun taslağını yazmak (veri bölmesi, özellik çıkarma, lojistik regresyon, ince ayar, öğrenme eğrisi).
- D3 deneyi için kodu yazmak ve Colab defterini hazırlamak.
- Hata mesajlarının (kurulum, bozuk ağırlık dosyası, klasör yapısı) çözümünü bulmak.
- Ödev metnini ve kavramları (sabit gövde, ince ayar, macro-F1, ön işleme) açıklamak.
- Teslim dosyalarının (bireysel not, lisans notu, bu beyan) taslağını hazırlamak ve CSV çıktılarından biçimli Excel (`.xlsx`) tabloları üretmek.

**Etkilediği dosyalar:** `grup5_deney.py` (Adım 1–5, D3 hücreleri), `d3_govde.py`, `Grup5_D3_Colab.ipynb`; `bireysel_not_D3.md`, `veri_ve_lisans_notu.md`, `yz_beyani.md` ve `*.xlsx` tablo dosyaları.

**Nasıl doğruladım:** Kodu kendim çalıştırdım; sonuçlar kendi çalıştırmamın çıktısıdır, yapay zekâ sayı üretmedi. Veri bölmesinin tutarlılığı `gorsel_kimlikleri.json` karşılaştırmasıyla kontrol edildi. ResNet-18 ve ConvNeXt-Tiny sonuçları yerel RTX 4060 ve Colab T4 çalıştırmalarında birbirine yakın çıktı (ResNet-18 0,876 / 0,876; ConvNeXt-Tiny 0,936 / 0,937). Tahminler çalıştırmadan önce yazılıp ayrı commit olarak yüklendi.
