#!/usr/bin/env python3
"""RTX 3050 GPU üzerinde 480p kamera bozulma augmentasyonlu MobileNetV3 TİD Alfabesi eğitimi.

Kullanım:
    python3 training/egit.py --veri training/veri --cikti training/ciktilar --epoch 15 --batch 32
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


class Webcam480pAugment:
    """480p düşük kaliteli USB kamera gürültüsü, bulanıklık ve JPEG sıkıştırma benzetimi."""

    def __init__(self, p: float = 0.65):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        if random.random() < 0.45:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.4, 1.4)))
        if random.random() < 0.50:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=random.randint(35, 80))
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        if random.random() < 0.50:
            arr = np.asarray(img, dtype=np.float32)
            std = random.uniform(3.0, 12.0)
            arr = np.clip(arr + np.random.normal(0.0, std, arr.shape), 0, 255).astype(np.uint8)
            img = Image.fromarray(arr)
        return img


class CLAHEOnIsleme:
    """Çıkarım anıyla birebir aynı uyarlamalı kontrast (CLAHE) iyileştirmesi."""

    def __call__(self, img: Image.Image) -> Image.Image:
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l_kanali, a_kanali, b_kanali = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        lab = cv2.merge((clahe.apply(l_kanali), a_kanali, b_kanali))
        rgb = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)


def model_olustur(mimari: str, sinif_sayisi: int, on_egitimli: bool = True) -> nn.Module:
    if mimari == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if on_egitimli else None
        model = models.mobilenet_v3_small(weights=weights)
    else:
        weights = models.MobileNet_V3_Large_Weights.DEFAULT if on_egitimli else None
        model = models.mobilenet_v3_large(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, sinif_sayisi)
    return model


def metrikleri_hesapla(gercek: list[int], tahmin: list[int], siniflar: list[str]) -> dict:
    n = len(siniflar)
    cm = np.zeros((n, n), dtype=np.int64)
    for g, t in zip(gercek, tahmin):
        cm[g, t] += 1

    sinif_raporu = {}
    f1_list, prec_list, rec_list = [], [], []
    for i, ad in enumerate(siniflar):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        prec_list.append(prec)
        rec_list.append(rec)
        f1_list.append(f1)
        sinif_raporu[ad] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "destek": int(cm[i, :].sum()),
        }

    # En çok karışan çiftleri raporla
    karisikliklar = []
    for i in range(n):
        for j in range(n):
            if i != j and cm[i, j] > 0:
                karisikliklar.append((int(cm[i, j]), siniflar[i], siniflar[j]))
    karisikliklar.sort(reverse=True)

    dogruluk = float(np.trace(cm) / max(1, cm.sum()))
    return {
        "macro_f1": round(float(np.mean(f1_list)), 4),
        "top1_accuracy": round(dogruluk, 4),
        "precision_macro": round(float(np.mean(prec_list)), 4),
        "recall_macro": round(float(np.mean(rec_list)), 4),
        "en_cok_karisanlar": [
            {"gercek": g, "tahmin": t, "adet": a} for a, g, t in karisikliklar[:10]
        ],
        "sinif_raporu": sinif_raporu,
        "karisiklik_matrisi": cm.tolist(),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="TİD Alfabesi MobileNetV3 eğitimi")
    ap.add_argument("--veri", type=Path, default=Path("training/veri"))
    ap.add_argument("--cikti", type=Path, default=Path("training/ciktilar"))
    ap.add_argument("--mimari", choices=("mobilenet_v3_large", "mobilenet_v3_small"), default="mobilenet_v3_large")
    ap.add_argument("--epoch", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--baslangic-agirlik", type=Path, default=None, help="İnce ayar (fine-tune) için .pt dosyası")
    args = ap.parse_args()

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Eğitim cihazı: {cihaz}" + (f" ({torch.cuda.get_device_name(0)})" if cihaz.type == "cuda" else ""))

    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.90, 1.10)),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.03),
        Webcam480pAugment(p=0.65),
        CLAHEOnIsleme(),
        transforms.ToTensor(),
        norm,
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        CLAHEOnIsleme(),
        transforms.ToTensor(),
        norm,
    ])

    train_ds = datasets.ImageFolder(args.veri / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(args.veri / "val", transform=val_tf)
    siniflar = train_ds.classes

    pin = cihaz.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=pin)

    model = model_olustur(args.mimari, len(siniflar), on_egitimli=(args.baslangic_agirlik is None))
    if args.baslangic_agirlik and args.baslangic_agirlik.is_file():
        ckpt = torch.load(args.baslangic_agirlik, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"İnce ayar için ağırlık yüklendi: {args.baslangic_agirlik}")
    model.to(cihaz)

    kriter = nn.CrossEntropyLoss(label_smoothing=0.05)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epoch)
    scaler = torch.amp.GradScaler("cuda", enabled=(cihaz.type == "cuda"))

    args.cikti.mkdir(parents=True, exist_ok=True)
    en_iyi_f1 = -1.0
    baslangic = time.time()

    for ep in range(1, args.epoch + 1):
        model.train()
        toplam_kayip = 0.0
        for x, y in train_loader:
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(cihaz.type == "cuda")):
                out = model(x)
                loss = kriter(out, y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            toplam_kayip += float(loss.item()) * x.size(0)
        zamanlayici.step()

        model.eval()
        gercek, tahmin = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(cihaz, non_blocking=True)
                preds = model(x).argmax(dim=1).cpu().tolist()
                tahmin.extend(preds)
                gercek.extend(y.tolist())

        rapor = metrikleri_hesapla(gercek, tahmin, siniflar)
        ort_kayip = toplam_kayip / max(1, len(train_ds))
        print(
            f"Epoch {ep:02d}/{args.epoch} | kayip={ort_kayip:.4f} | "
            f"val_macro_f1={rapor['macro_f1']:.4f} | val_acc={rapor['top1_accuracy']:.4f}"
        )

        if rapor["macro_f1"] > en_iyi_f1:
            en_iyi_f1 = rapor["macro_f1"]
            torch.save(
                {
                    "mimari": args.mimari,
                    "siniflar": siniflar,
                    "model_state_dict": model.state_dict(),
                    "val_macro_f1": en_iyi_f1,
                    "val_top1_accuracy": rapor["top1_accuracy"],
                },
                args.cikti / "best.pt",
            )
            (args.cikti / "dogrulama_raporu.json").write_text(
                json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )

    gecen = time.time() - baslangic
    (args.cikti / "siniflar.json").write_text(
        json.dumps(siniflar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Eğitim tamamlandı ({gecen:.1f} sn). En iyi val Macro-F1: {en_iyi_f1:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
