"""T3 Gemstone O1 (AM67A C7x+MMA TIDL) ve CPU için TİD Alfabesi çıkarım motoru."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ORTALAMA = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def roi_koordinatlari(genislik: int, yukseklik: int, oran: float = 0.72) -> tuple[int, int, int, int]:
    """Göğüs önü çift-el kare ROI koordinatları (yüz kadraj dışında kalır)."""
    kenar = int(min(genislik, yukseklik) * oran)
    x1 = (genislik - kenar) // 2
    y1 = max(0, yukseklik - kenar - int(yukseklik * 0.05))
    return x1, y1, x1 + kenar, y1 + kenar


def goruntu_on_isle(goruntu_bgr: np.ndarray, boyut: int = 224) -> np.ndarray:
    """CLAHE kontrast iyileştirme + ImageNet normalizasyonu -> NCHW float32 tensör."""
    if goruntu_bgr.shape[0] != boyut or goruntu_bgr.shape[1] != boyut:
        goruntu_bgr = cv2.resize(goruntu_bgr, (boyut, boyut), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(goruntu_bgr, cv2.COLOR_BGR2LAB)
    l_k, a_k, b_k = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab = cv2.merge((clahe.apply(l_k), a_k, b_k))
    rgb = cv2.cvtColor(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return (arr - ORTALAMA) / STD


def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


class TIDSiniflandirici:
    """AM67A TIDLExecutionProvider (öncelikli) veya CPUExecutionProvider ile TİD harf çıkarımı."""

    def __init__(
        self,
        model_dizini: Path,
        model_adi: str = "tid_alfabe.onnx",
        sadece_cpu: bool = False,
    ) -> None:
        self.model_dizini = Path(model_dizini)
        self.model_yolu = self.model_dizini / model_adi
        self.siniflar: list[str] = json.loads(
            (self.model_dizini / "siniflar.json").read_text(encoding="utf-8")
        )
        self.tidl_artifacts = self.model_dizini / "tidl_artifacts"
        self.aktif_saglayici = "CPUExecutionProvider"

        mevcut_saglayicilar = ort.get_available_providers()
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4

        if (
            not sadece_cpu
            and "TIDLExecutionProvider" in mevcut_saglayicilar
            and self.tidl_artifacts.is_dir()
            and any(self.tidl_artifacts.iterdir())
        ):
            tidl_secenekleri = {
                "artifacts_folder": str(self.tidl_artifacts.resolve()),
                "tidl_tools_path": os.environ.get("TIDL_TOOLS_PATH", ""),
                "debug_level": 0,
            }
            self.oturum = ort.InferenceSession(
                str(self.model_yolu),
                providers=["TIDLExecutionProvider", "CPUExecutionProvider"],
                provider_options=[tidl_secenekleri, {}],
                sess_options=so,
            )
            self.aktif_saglayici = "TIDLExecutionProvider"
        else:
            self.oturum = ort.InferenceSession(
                str(self.model_yolu),
                providers=["CPUExecutionProvider"],
                sess_options=so,
            )
            self.aktif_saglayici = "CPUExecutionProvider"

        self.girdi_adi = self.oturum.get_inputs()[0].name

    def tahmin_et_tensor(self, girdi: np.ndarray) -> tuple[str, float, np.ndarray]:
        cikti = self.oturum.run(None, {self.girdi_adi: girdi})[0][0]
        olasiliklar = softmax(cikti)
        en_iyi = int(np.argmax(olasiliklar))
        return self.siniflar[en_iyi], float(olasiliklar[en_iyi]), olasiliklar

    def tahmin_et_bgr(self, goruntu_bgr: np.ndarray) -> tuple[str, float, np.ndarray]:
        girdi = goruntu_on_isle(goruntu_bgr)
        return self.tahmin_et_tensor(girdi)
