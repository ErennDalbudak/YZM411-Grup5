import json
import os
import platform
import random
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import accuracy_score, f1_score

# ==========================================
# 1. SABIT TOHUM (SEED) VE DONANIM AYARLARI
# ==========================================
SEED = 42
def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
hw_name = torch.cuda.get_device_name(0) if device.type == "cuda" else f"CPU ({platform.processor()})"
print(f"Kullanilan Donanim: {hw_name} | PyTorch: {torch.__version__}")

# ==========================================
# 2. ON ISLEME (AGIRLIKLA TAM UYUMLU)
# ==========================================
weights = ResNet18_Weights.IMAGENET1K_V1
# Not: Gruba gore 224 veya GPU yoksa 160 secebilirsiniz. Tum grup ayni boyutu kullanmalidir!
IMG_SIZE = 224

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
eval_transform = train_transform  # Tek degiskenli deneyde veri artirma yok, ayni donusum

# ==========================================
# 3. VERI SETI VE GELISTIRME / KONTROL AYRIMI
# ==========================================
trainval_raw = OxfordIIITPet(root="./data", split="trainval", download=True, transform=train_transform)
val_raw_eval = OxfordIIITPet(root="./data", split="trainval", download=False, transform=eval_transform)
test_raw_eval = OxfordIIITPet(root="./data", split="test", download=True, transform=eval_transform)

num_classes = len(trainval_raw.classes)  # 37 cins
assert num_classes == 37, "Sinif sayisi 37 olmalidir!"

def split_per_class(dataset, counts_per_class, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.array(dataset._labels)
    splits = [[] for _ in counts_per_class]
    for c in range(num_classes):
        cls_indices = np.where(labels == c)[0]
        perm = rng.permutation(cls_indices)
        start = 0
        for i, cnt in enumerate(counts_per_class):
            splits[i].extend(perm[start:start + cnt].tolist())
            start += cnt
    return splits

# Geliştirme: sınıf başına 45 eğitim / 15 doğrulama (toplam 60)
train_idx, val_idx = split_per_class(trainval_raw, [45, 15], seed=SEED)
# Kontrol: resmi test bölmesinden sınıf başına 25 görüntü
(test_idx,) = split_per_class(test_raw_eval, [25], seed=SEED)

# GitHub'a yuklenecek goruntu kimlik listesini kaydet (goruntuleri yuklemeyin!)
image_manifest = {
    "seed": SEED,
    "img_size": IMG_SIZE,
    "train_files": [os.path.basename(str(trainval_raw._images[i])) for i in train_idx],
    "val_files": [os.path.basename(str(val_raw_eval._images[i])) for i in val_idx],
    "control_files": [os.path.basename(str(test_raw_eval._images[i])) for i in test_idx],
}
with open("secilen_goruntuler.json", "w", encoding="utf-8") as f:
    json.dump(image_manifest, f, indent=2, ensure_ascii=False)

BATCH_SIZE = 32
train_loader = DataLoader(Subset(trainval_raw, train_idx), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(Subset(val_raw_eval, val_idx), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(Subset(test_raw_eval, test_idx), batch_size=BATCH_SIZE, shuffle=False)

print(f"Veri Bolunmesi -> Egitim: {len(train_idx)} | Dogrulama: {len(val_idx)} | Kontrol: {len(test_idx)}")

# ==========================================
# 4. MODEL OLUSTURMA VE EGITIM FONKSIYONLARI
# ==========================================
def build_resnet18_unfrozen(mode: str, num_classes: int = 37):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    # Once tum katmanlari dondur
    for param in model.parameters():
        param.requires_grad = False

    # Secilen moda gore katmanlari ac
    if mode == "yalniz_fc":
        trainable_prefixes = ("fc",)
    elif mode == "layer4_fc":
        trainable_prefixes = ("layer4", "fc")
    elif mode == "layer3_layer4_fc":
        trainable_prefixes = ("layer3", "layer4", "fc")
    else:
        raise ValueError(f"Gecersiz mod: {mode}")

    for name, param in model.named_parameters():
        if name.startswith(trainable_prefixes):
            param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    return model.to(device), trainable_params, total_params

def evaluate(model, loader):
    model.eval()
    all_preds, all_targets = [], []
    with torch.inference_mode():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(y.numpy())
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro")
    return acc, macro_f1

def train_and_eval(mode: str, lr: float, epochs: int, evaluate_control: bool = False):
    seed_everything(SEED)
    model, trainable_params, total_params = build_resnet18_unfrozen(mode, num_classes)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    start_time = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
    elapsed_sec = time.perf_counter() - start_time

    val_acc, val_f1 = evaluate(model, val_loader)
    ctrl_acc, ctrl_f1 = (None, None)
    if evaluate_control:
        ctrl_acc, ctrl_f1 = evaluate(model, test_loader)

    return {
        "mode": mode,
        "lr": lr,
        "epochs": epochs,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "time_sec": round(elapsed_sec, 2),
        "val_acc": round(val_acc, 4),
        "val_f1": round(val_f1, 4),
        "ctrl_acc": round(ctrl_acc, 4) if ctrl_acc is not None else None,
        "ctrl_f1": round(ctrl_f1, 4) if ctrl_f1 is not None else None,
    }

# ==========================================
# 5. ADIM 3: DOGRULAMADA AYAR SECIMI (YALNIZ VAL KULLANILIR!)
# ==========================================
print("\n--- Adim 3: Dogrulama Kumesinde LR ve Epoch Secimi (layer4 + fc) ---")
best_val_acc = -1.0
best_cfg = None

for cand_lr in [1e-4, 3e-4, 1e-3]:
    for cand_ep in [5, 10]:
        res = train_and_eval("layer4_fc", lr=cand_lr, epochs=cand_ep, evaluate_control=False)
        print(f"Aday lr={cand_lr}, epoch={cand_ep} -> Val Acc: {res['val_acc']:.4f} | Val Macro-F1: {res['val_f1']:.4f} | Sure: {res['time_sec']}s")
        if res["val_acc"] > best_val_acc:
            best_val_acc = res["val_acc"]
            best_cfg = (cand_lr, cand_ep)

FIXED_LR, FIXED_EPOCHS = best_cfg
print(f"\nDondurulan En Iyi Ayarlar -> LR: {FIXED_LR}, EPOCHS: {FIXED_EPOCHS}")

# ==========================================
# 6. D1 DENEYI: ACILAN KATMANLAR (TEK DEGISKENLI)
# ==========================================
print("\n--- D1 Deneyi Sonuclari (Sabit Ayarlarla Kontrol Kumesi) ---")
d1_results = []
for mode in ["yalniz_fc", "layer4_fc", "layer3_layer4_fc"]:
    res = train_and_eval(mode, lr=FIXED_LR, epochs=FIXED_EPOCHS, evaluate_control=True)
    d1_results.append(res)
    print(
        f"Mod: {res['mode']:18s} | Eg.Param: {res['trainable_params']:8d} | "
        f"Val Acc/F1: {res['val_acc']:.4f}/{res['val_f1']:.4f} | "
        f"Kontrol Acc/F1: {res['ctrl_acc']:.4f}/{res['ctrl_f1']:.4f} | "
        f"Sure: {res['time_sec']}s"
    )