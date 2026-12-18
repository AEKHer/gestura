#!/usr/bin/env python3
"""ONNX modelini TI AM67A (J722S) C7x DSP + MMA hızlandırıcısı için TIDL ile derler.

Bu betik x86_64 üzerinde TI edgeai-tidl-tools (SDK 11_00_00, SOC=am67a) ortamında çalıştırılır.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def on_isle(yol: Path) -> np.ndarray:
    bgr = cv2.imread(str(yol))
    bgr = cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_k, a_k, b_k = cv2.split(lab)
    lab = cv2.merge((cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_k), a_k, b_k))
    rgb = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return (arr - ORTALAMA) / STD


def main() -> int:
    ap = argparse.ArgumentParser(description="TI AM67A TIDL ONNX derleyici")
    ap.add_argument("--model", type=Path, default=Path("model/tid_alfabe.onnx"))
    ap.add_argument("--kalibrasyon", type=Path, default=Path("training/veri/calib"))
    ap.add_argument("--cikti", type=Path, default=Path("model/tidl_artifacts"))
    ap.add_argument("--tensor-bits", type=int, default=8, choices=(8, 16))
    ap.add_argument("--accuracy-level", type=int, default=0, choices=(0, 1))
    args = ap.parse_args()

    tidl_tools_path = os.environ.get("TIDL_TOOLS_PATH", "")
    if not tidl_tools_path:
        raise RuntimeError("TIDL_TOOLS_PATH ortam değişkeni tanımlı değil (edgeai-tidl-tools ortamında çalıştırın).")

    kalibrasyon_dosyalari = sorted(args.kalibrasyon.glob("*.jpg"))
    if not kalibrasyon_dosyalari:
        raise RuntimeError(f"Kalibrasyon görüntüsü bulunamadı: {args.kalibrasyon}")

    if args.cikti.exists():
        shutil.rmtree(args.cikti)
    args.cikti.mkdir(parents=True, exist_ok=True)

    derleme_secenekleri = {
        "tidl_tools_path": tidl_tools_path,
        "artifacts_folder": str(args.cikti.resolve()),
        "tensor_bits": args.tensor_bits,
        "accuracy_level": args.accuracy_level,
        "advanced_options:calibration_frames": min(50, len(kalibrasyon_dosyalari)),
        "advanced_options:calibration_iterations": 10 if args.accuracy_level == 1 else 1,
        "debug_level": 1,
    }

    so = ort.SessionOptions()
    oturum = ort.InferenceSession(
        str(args.model),
        providers=["TIDLCompilationProvider", "CPUExecutionProvider"],
        provider_options=[derleme_secenekleri, {}],
        sess_options=so,
    )
    girdi_adi = oturum.get_inputs()[0].name

    for idx, yol in enumerate(kalibrasyon_dosyalari[:50], 1):
        oturum.run(None, {girdi_adi: on_isle(yol)})
        if idx % 10 == 0 or idx == min(50, len(kalibrasyon_dosyalari)):
            print(f"Kalibrasyon: {idx}/{min(50, len(kalibrasyon_dosyalari))}")

    print(f"TIDL derleme tamamlandı: {args.cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
