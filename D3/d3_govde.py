"""
YZM 411 - Grup 5 - D3: Gövde karşılaştırması (ResNet-18, ConvNeXt-Tiny, ViT-B/16; sabit gövde + aynı lojistik regresyon başlığı)

Dayanıklı sürüm: her gövdenin sonucu biter bitmez onbellek/ klasörüne kaydedilir.
Bilgisayar kapanırsa scripti tekrar çalıştırın; biten gövdeler yeniden hesaplanmaz.
Veri bölmesi grup5_deney.py ile BİREBİR aynıdır (seed=42, aynı kod).
"""
import matplotlib
matplotlib.use("Agg")
import os, json, time, random, platform, pickle
import numpy as np, pandas as pd, torch, torch.nn as nn
import torchvision, sklearn
from torchvision import datasets, models
from PIL import Image
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
HW = torch.cuda.get_device_name(0) if dev == "cuda" else (platform.processor() or platform.machine() or "CPU")
ENV = dict(seed=SEED, device=dev, hardware=HW, torch=torch.__version__,
           torchvision=torchvision.__version__, sklearn=sklearn.__version__, python=platform.python_version())
print(ENV)
os.makedirs("ciktilar", exist_ok=True)
os.makedirs("onbellek", exist_ok=True)

# ---------------- Adım 1: veri bölmesi (grup5_deney.py ile aynı) ----------------
ROOT = "data"
trainval = datasets.OxfordIIITPet(ROOT, split="trainval", target_types="category", download=True)
test = datasets.OxfordIIITPet(ROOT, split="test", target_types="category", download=True)
classes = trainval.classes
lab_tv = np.array(trainval._labels); lab_te = np.array(test._labels)

rng = np.random.default_rng(SEED)
tr_grid = np.zeros((37, 45), dtype=int)
va_idx, ctrl_idx = [], []
for c in range(37):
    pool = rng.permutation(np.where(lab_tv == c)[0])[:60]
    tr_grid[c] = pool[:45]
    va_idx += list(pool[45:60])
    ctrl_idx += list(rng.permutation(np.where(lab_te == c)[0])[:25])
tr_idx = tr_grid.flatten()
va_idx = np.array(va_idx); ctrl_idx = np.array(ctrl_idx)
y_tr, y_va, y_ctrl = lab_tv[tr_idx], lab_tv[va_idx], lab_te[ctrl_idx]
print("eğitim/doğrulama/kontrol:", len(tr_idx), len(va_idx), len(ctrl_idx))
assert len(set(tr_idx) & set(va_idx)) == 0

kontrol_adlari = [test._images[i].name for i in ctrl_idx]
# bölme kimlik listesi daha önce yazıldıysa aynı mı diye doğrula
kimlik_dosyasi = "ciktilar/gorsel_kimlikleri.json"
if os.path.exists(kimlik_dosyasi):
    eski = json.load(open(kimlik_dosyasi))
    assert eski["kontrol"] == kontrol_adlari, "Bölme önceki çalıştırmayla uyuşmuyor!"
    print("Bölme, gorsel_kimlikleri.json ile birebir aynı.")

def load(ds, idxs):
    return [Image.open(ds._images[i]).convert("RGB") for i in idxs]
imgs_tr, imgs_va, imgs_ctrl = load(trainval, tr_idx), load(trainval, va_idx), load(test, ctrl_idx)
print("görüntüler belleğe alındı")

# ---------------- Ortak yardımcılar ----------------
def sync():
    if dev == "cuda":
        torch.cuda.synchronize()

@torch.inference_mode()
def extract(model, tfm, imgs, bs=32):
    out = []
    for i in range(0, len(imgs), bs):
        x = torch.stack([tfm(im) for im in imgs[i:i + bs]]).to(dev)
        out.append(model(x).float().cpu())
    return torch.cat(out).numpy()

def timed_extract(model, tfm, imgs):
    extract(model, tfm, imgs[:64]); sync()          # ısınma
    sync(); t0 = time.perf_counter()
    f = extract(model, tfm, imgs)
    sync()
    return f, time.perf_counter() - t0

BACKBONES = {
    "resnet18":      (models.resnet18,      models.ResNet18_Weights.IMAGENET1K_V1),
    "convnext_tiny": (models.convnext_tiny, models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
    "vit_b_16":      (models.vit_b_16,      models.ViT_B_16_Weights.IMAGENET1K_V1),
}

def get_backbone(name):
    fn, w = BACKBONES[name]
    m = fn(weights=w)
    if name == "resnet18":
        m.fc = nn.Identity()                  # 512
    elif name == "convnext_tiny":
        m.classifier[2] = nn.Identity()       # LayerNorm2d + Flatten kalır -> 768
    else:
        m.heads = nn.Identity()               # sınıf belirteci -> 768
    return m.eval().to(dev), w.transforms(), w

C_GRID = [0.001, 0.01, 0.1, 1, 10, 100]
def make_clf(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))

def select_C(Xtr, ytr, Xva, yva):
    best_acc, best_C = -1, None
    for C in C_GRID:                           # yalnız doğrulamada seçilir
        a = accuracy_score(yva, make_clf(C).fit(Xtr, ytr).predict(Xva))
        if a > best_acc:
            best_acc, best_C = a, C
    return best_C, best_acc

# ---------------- D3: her gövde, önbellekli ----------------
def run_frozen(name):
    yol = f"onbellek/{name}.pkl"
    if os.path.exists(yol):
        print(f"{name}: önbellekten yüklendi ({yol})")
        return pickle.load(open(yol, "rb"))
    m, tfm, w = get_backbone(name)
    all_imgs = imgs_tr + imgs_va + imgs_ctrl
    f, t = timed_extract(m, tfm, all_imgs)
    n1, n2 = len(imgs_tr), len(imgs_tr) + len(imgs_va)
    Xtr, Xva, Xc = f[:n1], f[n1:n2], f[n2:]
    C, va_acc = select_C(Xtr, y_tr, Xva, y_va)
    clf = make_clf(C).fit(Xtr, y_tr)
    pred = clf.predict(Xc)
    r = dict(weights=str(w), dim=int(f.shape[1]), C=C, val_acc=float(va_acc),
             ctrl_acc=float(accuracy_score(y_ctrl, pred)),
             ctrl_f1=float(f1_score(y_ctrl, pred, average="macro")),
             extract_s=float(t), extract_ms_per_img=float(1000 * t / len(all_imgs)),
             pred=pred, transforms=str(tfm), hardware=HW, n_images=len(all_imgs))
    pickle.dump(r, open(yol + ".tmp", "wb")); os.replace(yol + ".tmp", yol)
    del m
    if dev == "cuda":
        torch.cuda.empty_cache()
    print(f"{name}: dim={r['dim']} C={C} val={va_acc:.3f} ctrl_acc={r['ctrl_acc']:.3f} "
          f"macroF1={r['ctrl_f1']:.3f} süre={t:.1f}s ({r['extract_ms_per_img']:.1f} ms/görüntü)", flush=True)
    return r

ORDER = ["resnet18", "convnext_tiny", "vit_b_16"]
RES = {k: run_frozen(k) for k in ORDER}

d3 = pd.DataFrame([dict(govde=k, agirlik=RES[k]["weights"], ozellik_boyutu=RES[k]["dim"], C=RES[k]["C"],
                        gelistirme_acc=round(RES[k]["val_acc"], 4),
                        kontrol_acc=round(RES[k]["ctrl_acc"], 4),
                        kontrol_macroF1=round(RES[k]["ctrl_f1"], 4),
                        ozellik_cikarma_s=round(RES[k]["extract_s"], 2),
                        ms_per_goruntu=round(RES[k]["extract_ms_per_img"], 2),
                        donanim=RES[k]["hardware"]) for k in ORDER])
d3.to_csv("ciktilar/d3_govde.csv", index=False)
print(d3.to_string(index=False))
for k in ORDER:
    print(k, "→", RES[k]["transforms"].replace("\n", " "))

# ---------------- Hata incelemesi ----------------
wrong = np.where(RES["resnet18"]["pred"] != y_ctrl)[0]
rng2 = np.random.default_rng(SEED)
chosen = rng2.choice(wrong, size=min(2, len(wrong)), replace=False)
fig, ax = plt.subplots(1, len(chosen), figsize=(5 * len(chosen), 4))
ax = np.atleast_1d(ax)
err_rows = []
for a_, i in zip(ax, chosen):
    a_.imshow(imgs_ctrl[i]); a_.axis("off")
    a_.set_title(f"{kontrol_adlari[i]}\ngerçek={classes[y_ctrl[i]]}", fontsize=9)
    row = dict(dosya=kontrol_adlari[i], gercek=classes[y_ctrl[i]])
    for k in ORDER:
        row[k] = classes[RES[k]["pred"][i]]
    err_rows.append(row)
plt.tight_layout(); plt.savefig("ciktilar/hata_ornekleri.png", dpi=150)
err_df = pd.DataFrame(err_rows); err_df.to_csv("ciktilar/hata_ornekleri.csv", index=False)
print(err_df.to_string(index=False))

fix_rows = []
for k in ["convnext_tiny", "vit_b_16"]:
    fixed = int((RES[k]["pred"][wrong] == y_ctrl[wrong]).sum())
    fix_rows.append(dict(govde=k, resnet18_hata_sayisi=len(wrong), duzelen=fixed, yuzde=round(100 * fixed / len(wrong), 1)))
    print(f"{k}: ResNet-18'in {len(wrong)} hatasından {fixed} tanesi doğru (%{100 * fixed / len(wrong):.1f})")
pd.DataFrame(fix_rows).to_csv("ciktilar/hata_sonrasi_kontrol.csv", index=False)

# ---------------- Sonuç tablosu satırları (D3) ----------------
TAHMIN = {
    "resnet18": "(tahmin.md'den yapıştırın)",
    "convnext_tiny": "(tahmin.md'den yapıştırın)",
    "vit_b_16": "(tahmin.md'den yapıştırın)",
}
rows = []
for k in ORDER:
    r = RES[k]
    rows.append({"Adım": "D3", "Yöntem ve ayar": f"{k} sabit gövde ({r['dim']}-b) + LR; C={r['C']}",
                 "Ölçüt": "Accuracy / macro-F1; özellik çıkarma süresi", "Tahmin": TAHMIN[k],
                 "Geliştirme": f"{r['val_acc']:.3f}",
                 "Kontrol": f"{r['ctrl_acc']:.3f} / {r['ctrl_f1']:.3f}; {r['extract_s']:.1f} s ({HW})",
                 "Not": "Tek değişken: gövde"})
for fr in fix_rows:
    rows.append({"Adım": "Hata sonrası kontrol", "Yöntem ve ayar": f"{fr['govde']}: ResNet-18 hatalarına bakış",
                 "Ölçüt": "Düzelen hata sayısı", "Tahmin": "(tahmin.md'den yapıştırın)",
                 "Geliştirme": "-", "Kontrol": f"{fr['duzelen']}/{fr['resnet18_hata_sayisi']}",
                 "Not": "Kontrol kümesi hata incelemesi"})
pd.DataFrame(rows).to_csv("ciktilar/d3_sonuc_tablosu.csv", index=False)

dump = {k: {kk: vv for kk, vv in v.items() if kk != "pred"} for k, v in RES.items()}
json.dump(dict(env=ENV, d3=dump), open("ciktilar/d3_tum_sonuclar.json", "w"), indent=1, default=str)
print("D3 BİTTİ. Kaydedildi: ciktilar/d3_govde.csv, hata_ornekleri.*, hata_sonrasi_kontrol.csv, d3_sonuc_tablosu.csv")
