#!/usr/bin/env python3
"""USB kameradan aralıklı ve yüz kontrollü, kontrol.py uyumlu yeni test-seti/ toplar.

Kullanım (proje klasöründen):
    python3 training/test_seti_topla.py --kamera 0 --cikti test-seti --adet 15 --aralik 0.8
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from siniflar import NO_GESTURE, SINIF_TO_HARF


def roi_koordinatlari(genislik: int, yukseklik: int, oran: float = 0.72) -> tuple[int, int, int, int]:
    """Göğüs önü çift-el kare ROI koordinatları (yüz üstte kadraj dışında kalır)."""
    kenar = int(min(genislik, yukseklik) * oran)
    x1 = (genislik - kenar) // 2
    y1 = max(0, yukseklik - kenar - int(yukseklik * 0.05))
    return x1, y1, x1 + kenar, y1 + kenar


def yuz_dedektoru_yukle() -> cv2.CascadeClassifier | None:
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


def siniflari_yukle(model_siniflar_yolu: Path) -> list[str]:
    if model_siniflar_yolu.is_file():
        return json.loads(model_siniflar_yolu.read_text(encoding="utf-8"))
    return [
        "a", "b", "c", "ch", "d", "e", "f", "g", "h", "i", "k",
        "l", "m", "n", NO_GESTURE, "o", "p", "r", "s", "t", "u", "v", "z",
    ]


def mevcut_adet(cikti: Path, sinif: str) -> int:
    klasor = cikti / "goruntuler" / sinif
    if not klasor.is_dir():
        return 0
    return sum(1 for p in klasor.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def sinifi_temizle(cikti: Path, sinif: str) -> None:
    klasor = cikti / "goruntuler" / sinif
    if not klasor.is_dir():
        return
    for p in klasor.iterdir():
        if p.is_file():
            p.unlink()


def ust_bilgi_ciz(kare: np.ndarray, x1: int, y1: int, x2: int, y2: int, satir1: str, satir2: str, renk: tuple[int, int, int]) -> np.ndarray:
    gorunum = kare.copy()
    cv2.rectangle(gorunum, (x1, y1), (x2, y2), renk, 2)
    cv2.rectangle(gorunum, (0, 0), (gorunum.shape[1], 62), (20, 20, 20), -1)
    cv2.putText(gorunum, satir1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, renk, 2)
    cv2.putText(gorunum, satir2, (10, 49), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 235, 235), 1)
    return gorunum


def main() -> int:
    kok = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Aralıklı ve yüz kontrollü yeni test-seti/ toplama aracı")
    ap.add_argument("--kamera", default="0", help="Kamera indeksi (0) veya aygıt yolu (/dev/video0)")
    ap.add_argument("--cikti", type=Path, default=kok / "test-seti", help="Hedef test-seti/ klasörü")
    ap.add_argument("--model-siniflar", type=Path, default=kok / "model" / "siniflar.json")
    ap.add_argument("--adet", type=int, default=15, help="Her sınıf için çekilecek kare sayısı")
    ap.add_argument("--aralik", type=float, default=0.8, help="İki kare arası bekleme süresi (sn)")
    ap.add_argument("--gecikme", type=float, default=2.5, help="SPACE sonrası çekime başlama gecikmesi (sn)")
    ap.add_argument("--boyut", type=int, default=224, help="Kaydedilecek görüntü boyutu")
    ap.add_argument("--ayna", action="store_true", help="Görüntüyü yatay çevir")
    args = ap.parse_args()

    siniflar = siniflari_yukle(args.model_siniflar)
    dedektor = yuz_dedektoru_yukle()
    if dedektor is None:
        print("UYARI: OpenCV Haar yüz dedektörü yüklenemedi; yüz kontrolü devre dışı.", file=sys.stderr)

    kaynak = int(args.kamera) if args.kamera.isdigit() else args.kamera
    cap = cv2.VideoCapture(kaynak)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    if not cap.isOpened():
        print(f"HATA: Kamera açılamadı: {args.kamera}", file=sys.stderr)
        return 1

    goruntuler_kok = args.cikti / "goruntuler"
    goruntuler_kok.mkdir(parents=True, exist_ok=True)
    (args.cikti / "siniflar.txt").write_text("\n".join(siniflar) + "\n", encoding="utf-8")

    pencere = "Gestura - Yeni Test Seti Toplayici"
    idx = 0
    ayna = args.ayna
    elenen_yuz_toplam = 0

    print("Kontroller: [SPACE] Aralikli cekim | [r] Sinifi sil & yeniden cek | [n]/[p] Sonraki/Onceki | [m] Ayna | [q] Cikis")
    print(f"Hedef: {len(siniflar)} sinif x {args.adet} kare = {len(siniflar) * args.adet} (aralik={args.aralik}s)")

    while True:
        ok, kare = cap.read()
        if not ok:
            continue
        if ayna:
            kare = cv2.flip(kare, 1)
        h, w = kare.shape[:2]
        x1, y1, x2, y2 = roi_koordinatlari(w, h)
        sinif = siniflar[idx]
        harf = SINIF_TO_HARF.get(sinif, sinif) or "BOS/GECIS"
        var_olan = mevcut_adet(args.cikti, sinif)
        ipucu = (
            "Elinizi indirin / gecis hareketi yapin"
            if sinif == NO_GESTURE
            else "Her karede aci/mesafeyi hafif degistirin"
        )
        g = ust_bilgi_ciz(
            kare, x1, y1, x2, y2,
            f"[{idx + 1}/{len(siniflar)}] {sinif} ({harf}) | Mevcut: {var_olan}/{args.adet}",
            f"SPACE: cek | r: sifirla | n/p: gec | m: ayna | q: cik | {ipucu}",
            (0, 220, 120) if var_olan >= args.adet else (0, 200, 255),
        )
        cv2.imshow(pencere, g)
        tus = cv2.waitKey(1) & 0xFF

        if tus == ord("q"):
            break
        elif tus == ord("n"):
            idx = (idx + 1) % len(siniflar)
        elif tus == ord("p"):
            idx = (idx - 1) % len(siniflar)
        elif tus == ord("m"):
            ayna = not ayna
        elif tus == ord("r"):
            sinifi_temizle(args.cikti, sinif)
            print(f"Temizlendi: {sinif}")
        elif tus == ord(" "):
            sinifi_temizle(args.cikti, sinif)
            hedef_dir = goruntuler_kok / sinif
            hedef_dir.mkdir(parents=True, exist_ok=True)

            iptal = False
            bitis = time.monotonic() + args.gecikme
            while time.monotonic() < bitis:
                ok2, kare2 = cap.read()
                if not ok2:
                    continue
                if ayna:
                    kare2 = cv2.flip(kare2, 1)
                kalan = max(0.0, bitis - time.monotonic())
                g2 = ust_bilgi_ciz(
                    kare2, x1, y1, x2, y2,
                    f"HAZIRLAN: {sinif} ({harf}) - {kalan:.1f} sn",
                    ipucu,
                    (0, 210, 255),
                )
                cv2.imshow(pencere, g2)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    iptal = True
                    break
            if iptal:
                break

            kaydedilen = 0
            son_cekim = 0.0
            yuz_uyarisi = False
            while kaydedilen < args.adet:
                ok2, kare2 = cap.read()
                if not ok2:
                    continue
                if ayna:
                    kare2 = cv2.flip(kare2, 1)
                simdi = time.monotonic()
                if simdi - son_cekim >= args.aralik:
                    roi = kare2[y1:y2, x1:x2]
                    roi_kucuk = cv2.resize(roi, (args.boyut, args.boyut), interpolation=cv2.INTER_AREA)
                    if yuz_var_mi(roi_kucuk, dedektor):
                        elenen_yuz_toplam += 1
                        yuz_uyarisi = True
                        son_cekim = simdi - args.aralik * 0.5
                    else:
                        kaydedilen += 1
                        yuz_uyarisi = False
                        son_cekim = simdi
                        dosya = hedef_dir / f"{sinif}_{kaydedilen:04d}.jpg"
                        cv2.imwrite(str(dosya), roi_kucuk, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

                kalan_aralik = max(0.0, args.aralik - (simdi - son_cekim))
                durum = "YUZ ALGILANDI - ATLANDI!" if yuz_uyarisi else f"Sonraki kareye: {kalan_aralik:.1f}s"
                g3 = ust_bilgi_ciz(
                    kare2, x1, y1, x2, y2,
                    f"CEKILIYOR {sinif} ({harf}): {kaydedilen}/{args.adet}",
                    f"{durum} | {ipucu}",
                    (0, 0, 255) if yuz_uyarisi else (60, 255, 60),
                )
                cv2.imshow(pencere, g3)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    iptal = True
                    break

            print(f"Tamamlandi: {sinif} -> {kaydedilen}/{args.adet} kare ({hedef_dir})")
            if iptal:
                break
            idx = (idx + 1) % len(siniflar)

    cap.release()
    cv2.destroyAllWindows()

    toplam = sum(mevcut_adet(args.cikti, s) for s in siniflar)
    print(f"Ozet: toplam={toplam} kare | yuz filtresiyle atlanan={elenen_yuz_toplam}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
