#!/usr/bin/env python3
"""Jüri değerlendirme betiği: test-seti/ üzerinde TIDLExecutionProvider ile Macro-F1, FPS ve gecikme ölçer."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from cikarim import TIDSiniflandirici, goruntu_on_isle

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def main() -> int:
    ap = argparse.ArgumentParser(description="Gestura TİD Alfabesi değerlendirme betiği")
    ap.add_argument("--test-seti", type=Path, required=True)
    ap.add_argument("--model-dizini", type=Path, required=True)
    ap.add_argument("--sonuc", type=Path, required=True)
    ap.add_argument("--sadece-cpu", action="store_true")
    args = ap.parse_args()

    siniflandirici = TIDSiniflandirici(args.model_dizini, sadece_cpu=args.sadece_cpu)
    sinif_to_idx = {ad: i for i, ad in enumerate(siniflandirici.siniflar)}

    goruntuler_kok = args.test_seti / "goruntuler"
    ornekler: list[tuple[Path, int]] = []
    for sinif_dir in sorted(goruntuler_kok.iterdir()):
        if not sinif_dir.is_dir() or sinif_dir.name not in sinif_to_idx:
            continue
        hedef_idx = sinif_to_idx[sinif_dir.name]
        for yol in sorted(sinif_dir.iterdir()):
            if yol.is_file() and yol.suffix.lower() in GORUNTU_UZANTILARI:
                ornekler.append((yol, hedef_idx))

    if not ornekler:
        raise RuntimeError(f"Test örneği bulunamadı: {goruntuler_kok}")

    # Isınma (warmup) — ilk derleme/önbellek yükleme süresini ölçümden ayır
    ilk_img = cv2.imread(str(ornekler[0][0]))
    if ilk_img is not None:
        ilk_tensor = goruntu_on_isle(ilk_img)
        for _ in range(5):
            siniflandirici.tahmin_et_tensor(ilk_tensor)

    gercek: list[int] = []
    tahmin: list[int] = []
    gecikmeler_ms: list[float] = []

    for yol, hedef_idx in ornekler:
        img = cv2.imread(str(yol))
        if img is None:
            continue
        t0 = time.perf_counter()
        pred_ad, _, _ = siniflandirici.tahmin_et_bgr(img)
        gecikmeler_ms.append((time.perf_counter() - t0) * 1000.0)
        gercek.append(hedef_idx)
        tahmin.append(sinif_to_idx[pred_ad])

    n = len(siniflandirici.siniflar)
    cm = np.zeros((n, n), dtype=np.int64)
    for g, t in zip(gercek, tahmin):
        cm[g, t] += 1

    f1_list, prec_list, rec_list = [], [], []
    for i in range(n):
        destek = int(cm[i, :].sum())
        if destek == 0:
            continue
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = destek - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        prec_list.append(prec)
        rec_list.append(rec)
        f1_list.append(f1)

    ort_ms = float(np.mean(gecikmeler_ms))
    p95_ms = float(np.percentile(gecikmeler_ms, 95))
    fps = 1000.0 / ort_ms if ort_ms > 0 else 0.0
    dogruluk = float(np.trace(cm) / max(1, cm.sum()))
    macro_f1 = float(np.mean(f1_list))

    sonuc = {
        "metrik_adi": "Macro-F1",
        "metrik_degeri": round(macro_f1, 4),
        "fps": round(fps, 2),
        "gecikme_ort_ms": round(ort_ms, 2),
        "gecikme_p95_ms": round(p95_ms, 2),
        "ornek_sayisi": len(gercek),
        "ek_metrikler": {
            "top1_accuracy": round(dogruluk, 4),
            "precision_macro": round(float(np.mean(prec_list)), 4),
            "recall_macro": round(float(np.mean(rec_list)), 4),
            "tidl_aktif": 1 if siniflandirici.aktif_saglayici == "TIDLExecutionProvider" else 0,
        },
    }

    args.sonuc.parent.mkdir(parents=True, exist_ok=True)
    args.sonuc.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Sağlayıcı: {siniflandirici.aktif_saglayici}")
    print(json.dumps(sonuc, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
