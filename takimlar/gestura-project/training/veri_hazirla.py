#!/usr/bin/env python3
"""Açık kaynak TİD Alfabesi veri setini eğitim, doğrulama, kalibrasyon ve yüzsüz test-seti olarak hazırlar.

Kullanım:
    python3 training/veri_hazirla.py \
        --kaynak training/ham_veri/tsl_dataset \
        --ek-veri training/ham_veri/kamera \
        --cikti training/veri \
        --test-seti test-seti \
        --test-ornek-sinif 15
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from siniflar import NO_GESTURE, sinif_adini_normallestir

GORUNTU_UZANTILARI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def yuz_dedektoru_yukle() -> cv2.CascadeClassifier | None:
    """OpenCV Haar yüz dedektörünü yükler (Şartname md. 8 kişisel veri kontrolü)."""
    yol = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not yol.is_file():
        return None
    det = cv2.CascadeClassifier(str(yol))
    return det if not det.empty() else None


def yuz_var_mi(goruntu_bgr: np.ndarray, dedektor: cv2.CascadeClassifier | None) -> bool:
    if dedektor is None:
        return False
    gri = cv2.cvtColor(goruntu_bgr, cv2.COLOR_BGR2GRAY)
    yuzler = dedektor.detectMultiScale(gri, scaleFactor=1.15, minNeighbors=5, minSize=(36, 36))
    return len(yuzler) > 0


def goruntu_topla(kok: Path) -> dict[str, list[Path]]:
    """Sınıf alt klasörlerinden görüntü yollarını toplar."""
    sonuc: dict[str, list[Path]] = {}
    if not kok.is_dir():
        return sonuc

    # Eğer alt dizinde doğrudan sınıf klasörleri yoksa bir seviye daha in (ör. Dataset/A, train/A)
    aday_kokler = [kok]
    for alt in sorted(kok.iterdir()):
        if alt.is_dir() and alt.name.lower() in {"dataset", "data", "train", "images", "turkish_sign_language"}:
            aday_kokler.append(alt)

    for arama_koku in aday_kokler:
        for alt in sorted(arama_koku.iterdir()):
            if not alt.is_dir():
                continue
            sinif = sinif_adini_normallestir(alt.name)
            if sinif is None:
                continue
            dosyalar = [
                p for p in sorted(alt.rglob("*"))
                if p.is_file() and p.suffix.lower() in GORUNTU_UZANTILARI
            ]
            if dosyalar:
                sonuc.setdefault(sinif, []).extend(dosyalar)
    return sonuc


def no_gesture_uret(
    mevcut_ornekler: dict[str, list[Path]],
    hedef_adet: int,
    cikti_dizini: Path,
    rng: random.Random,
) -> list[Path]:
    """Harfler arası geçiş ve boş göğüs/arka plan durumları için sentetik no_gesture örnekleri üretir."""
    cikti_dizini.mkdir(parents=True, exist_ok=True)
    uretilenler: list[Path] = []
    tum_goruntuler = [p for yollar in mevcut_ornekler.values() for p in yollar]
    np_rng = np.random.default_rng(rng.randint(0, 10_000))

    for i in range(hedef_adet):
        mod = i % 3
        if mod == 0:
            # Boş göğüs / tişört / düz arka plan + 480p sensör gürültüsü
            temel_renk = np_rng.integers(15, 220, size=(1, 1, 3), dtype=np.uint8)
            img = np.broadcast_to(temel_renk, (224, 224, 3)).copy()
            egim = np.linspace(-20, 20, 224, dtype=np.float32)[:, None, None]
            gurultu = np_rng.normal(0, rng.uniform(4.0, 16.0), size=(224, 224, 3))
            img = np.clip(img.astype(np.float32) + egim + gurultu, 0, 255).astype(np.uint8)
        elif mod == 1 and len(tum_goruntuler) >= 2:
            # İki harf arası bulanık geçiş karesi (hareket bulanıklığı + alfa karışımı)
            p1, p2 = rng.sample(tum_goruntuler, 2)
            g1 = cv2.imread(str(p1))
            g2 = cv2.imread(str(p2))
            if g1 is None or g2 is None:
                continue
            g1 = cv2.resize(g1, (224, 224))
            g2 = cv2.resize(g2, (224, 224))
            karisim = cv2.addWeighted(g1, 0.5, g2, 0.5, 0)
            k = rng.choice([15, 21, 27])
            img = cv2.GaussianBlur(karisim, (k, k), 0)
        else:
            # Kenar / kısmi gölge / el kadraj dışında
            tuval = np_rng.integers(20, 190, size=(224, 224, 3), dtype=np.uint8)
            img = cv2.GaussianBlur(tuval, (31, 31), 0)
            gurultu = np_rng.normal(0, 10.0, size=(224, 224, 3))
            img = np.clip(img.astype(np.float32) + gurultu, 0, 255).astype(np.uint8)

        hedef = cikti_dizini / f"ng_sentetik_{i:04d}.jpg"
        cv2.imwrite(str(hedef), img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        uretilenler.append(hedef)
    return uretilenler


def kare_kaydet(kaynak: Path, hedef: Path, boyut: int) -> bool:
    img = cv2.imread(str(kaynak))
    if img is None:
        return False
    if img.shape[0] != boyut or img.shape[1] != boyut:
        img = cv2.resize(img, (boyut, boyut), interpolation=cv2.INTER_AREA)
    hedef.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(hedef), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92]))


def main() -> int:
    ap = argparse.ArgumentParser(description="TİD Alfabesi eğitim ve jüri test seti hazırlayıcı")
    ap.add_argument("--kaynak", type=Path, required=True, help="Ana açık kaynak TİD veri seti klasörü")
    ap.add_argument("--ek-veri", type=Path, default=None, help="İsteğe bağlı kamera ince ayar klasörü")
    ap.add_argument("--cikti", type=Path, default=Path("training/veri"), help="Eğitim/doğrulama/kalibrasyon çıktısı")
    ap.add_argument("--test-seti", type=Path, default=Path("test-seti"), help="Jüri test-seti klasörü")
    ap.add_argument("--boyut", type=int, default=224, help="Hedef görüntü boyutu (varsayılan 224)")
    ap.add_argument("--sinif-basi-en-fazla", type=int, default=1000, help="Eğitimde sınıf başı en fazla örnek")
    ap.add_argument("--test-ornek-sinif", type=int, default=15, help="test-seti için sınıf başı ayrık örnek")
    ap.add_argument("--kalibrasyon-adet", type=int, default=64, help="TIDL INT8 kalibrasyon görüntü sayısı")
    ap.add_argument("--tohum", type=int, default=42, help="Rastgelelik tohumu")
    args = ap.parse_args()

    rng = random.Random(args.tohum)
    ornekler = goruntu_topla(args.kaynak)
    if args.ek_veri and args.ek_veri.is_dir():
        ek = goruntu_topla(args.ek_veri)
        for s, yollar in ek.items():
            ornekler.setdefault(s, []).extend(yollar)

    if not ornekler:
        print(f"HATA: {args.kaynak} içinde geçerli TİD sınıf klasörü bulunamadı.", file=sys.stderr)
        return 1

    # no_gesture sınıfı eksikse ya da azsa sentetik geçiş/arka plan örnekleriyle tamamla
    mevcut_ng = len(ornekler.get(NO_GESTURE, []))
    hedef_ng = max(300, min(args.sinif_basi_en_fazla, int(np.median([len(v) for v in ornekler.values()]))))
    if mevcut_ng < hedef_ng:
        sentetik_dizin = args.cikti / "_sentetik_no_gesture"
        if sentetik_dizin.exists():
            shutil.rmtree(sentetik_dizin)
        uretilen = no_gesture_uret(ornekler, hedef_ng - mevcut_ng, sentetik_dizin, rng)
        ornekler.setdefault(NO_GESTURE, []).extend(uretilen)

    siniflar = sorted(ornekler.keys())
    # Toplam test örneği kontrol.py sınırı olan 500'ü aşmasın
    test_sinif_basi = min(args.test_ornek_sinif, max(1, 460 // len(siniflar)))

    for alt in ("train", "val", "calib"):
        d = args.cikti / alt
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    test_goruntuler = args.test_seti / "goruntuler"
    if test_goruntuler.exists():
        shutil.rmtree(test_goruntuler)
    test_goruntuler.mkdir(parents=True, exist_ok=True)

    dedektor = yuz_dedektoru_yukle()
    elenen_yuz = 0
    ozet: dict[str, dict[str, int]] = {}
    kalibrasyon_havuzu: list[Path] = []

    for sinif in siniflar:
        yollar = list(ornekler[sinif])
        rng.shuffle(yollar)
        yollar = yollar[: args.sinif_basi_en_fazla + test_sinif_basi + 20]

        # Önce test-seti için yüzsüz ve eğitimden tamamen ayrık örnekleri seç
        test_secilen: list[Path] = []
        kalan: list[Path] = []
        for yol in yollar:
            if len(test_secilen) < test_sinif_basi:
                img = cv2.imread(str(yol))
                if img is None:
                    continue
                if yuz_var_mi(img, dedektor):
                    elenen_yuz += 1
                    continue
                test_secilen.append(yol)
            else:
                kalan.append(yol)

        n_val = max(10, int(len(kalan) * 0.12))
        val_secilen = kalan[:n_val]
        train_secilen = kalan[n_val:]

        for idx, yol in enumerate(test_secilen, 1):
            kare_kaydet(yol, test_goruntuler / sinif / f"{sinif}_{idx:04d}.jpg", args.boyut)
        for idx, yol in enumerate(val_secilen, 1):
            kare_kaydet(yol, args.cikti / "val" / sinif / f"{sinif}_{idx:04d}.jpg", args.boyut)
        for idx, yol in enumerate(train_secilen, 1):
            hedef = args.cikti / "train" / sinif / f"{sinif}_{idx:04d}.jpg"
            if kare_kaydet(yol, hedef, args.boyut) and idx <= 4:
                kalibrasyon_havuzu.append(hedef)

        ozet[sinif] = {
            "train": len(train_secilen),
            "val": len(val_secilen),
            "test": len(test_secilen),
        }

    # TIDL kalibrasyon görüntüleri (sınıflar arası dengeli)
    rng.shuffle(kalibrasyon_havuzu)
    for idx, yol in enumerate(kalibrasyon_havuzu[: args.kalibrasyon_adet], 1):
        shutil.copy2(yol, args.cikti / "calib" / f"calib_{idx:04d}.jpg")

    (args.test_seti / "siniflar.txt").write_text("\n".join(siniflar) + "\n", encoding="utf-8")
    (args.cikti / "ozet.json").write_text(
        json.dumps(
            {
                "sinif_sayisi": len(siniflar),
                "siniflar": siniflar,
                "elenen_yuz_sayisi": elenen_yuz,
                "dagilim": ozet,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    toplam_train = sum(v["train"] for v in ozet.values())
    toplam_val = sum(v["val"] for v in ozet.values())
    toplam_test = sum(v["test"] for v in ozet.values())
    print(f"Hazırlandı: {len(siniflar)} sınıf | train={toplam_train}, val={toplam_val}, test={toplam_test}")
    print(f"Yüz filtresiyle test-setinden elenen kare sayısı: {elenen_yuz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
