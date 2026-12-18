#!/usr/bin/env python3
"""Eğitilen PyTorch TİD modelini AM67A TIDL SDK 11.0 uyumlu statik ONNX (opset 13) biçimine aktarır.

Kullanım:
    python3 training/onnx_aktar.py --agirlik training/ciktilar/best.pt --cikti model/tid_alfabe.onnx
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from egit import model_olustur


def main() -> int:
    ap = argparse.ArgumentParser(description="PyTorch -> Statik ONNX (opset 13) dışa aktarıcı")
    ap.add_argument("--agirlik", type=Path, default=Path("training/ciktilar/best.pt"))
    ap.add_argument("--cikti", type=Path, default=Path("model/tid_alfabe.onnx"))
    args = ap.parse_args()

    ckpt = torch.load(args.agirlik, map_location="cpu", weights_only=False)
    mimari = ckpt["mimari"]
    siniflar = ckpt["siniflar"]

    model = model_olustur(mimari, len(siniflar), on_egitimli=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ornek_girdi = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    args.cikti.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        ornek_girdi,
        str(args.cikti),
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["girdi"],
        output_names=["cikti"],
    )

    onnx_model = onnx.load(str(args.cikti))
    onnx_model = onnx.shape_inference.infer_shapes(onnx_model)
    onnx.save(onnx_model, str(args.cikti))
    onnx.checker.check_model(onnx_model)

    # PyTorch vs ONNX Runtime sayısal tutarlılık doğrulaması
    with torch.no_grad():
        pt_out = model(ornek_girdi).numpy()
    sess = ort.InferenceSession(str(args.cikti), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"girdi": ornek_girdi.numpy()})[0]
    fark = float(np.max(np.abs(pt_out - ort_out)))

    sinif_dosyasi = args.cikti.parent / "siniflar.json"
    sinif_dosyasi.write_text(json.dumps(siniflar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    boyut_mb = args.cikti.stat().st_size / (1024 * 1024)
    print(f"ONNX aktarıldı: {args.cikti} ({boyut_mb:.2f} MB) | max_diff={fark:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
