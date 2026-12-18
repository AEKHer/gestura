#!/usr/bin/env python3
"""480p USB kameradan yalnızca göğüs önü çift-el ROI penceresini kırparak TİD ince ayar verisi toplar.

Kullanım (PC veya O1):
    python3 training/kamera_veri_topla.py --kamera 0 --cikti training/ham_veri/kamera --kare-sayisi 40
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from siniflar import NO_GESTURE, SINIF_TO_HARF

VARSAYILAN_SINIFLAR = [
    "a", "b", "c", "ch", "d", "e", "f", "g", "h", "i", "k",
    "l", "m", "n", "o", "p", "r", "s", "t", "u", "v", "z",
    NO_GESTURE,
]


def roi_koordinatlari(genislik: int, yukseklik: int, oran: float = 0.72) -> tuple[int, int, int, int]:
    """Göğüs önü çift-el kare ROI koordinatları (yüz üstte kadraj dışında kalır)."""
    kenar = int(min(genislik, yukseklik) * oran)
    x1 = (genislik - kenar) // 2
    y1 = max(0, yukseklik - kenar - int(yukseklik * 0.05))
    return x1, y1, x1 + kenar, y1 + kenar


def main() -> int:
    ap = argparse.ArgumentParser(description="Göğüs önü çift-el ROI TİD veri toplama aracı")
    ap.add_argument("--kamera", default="0", help="Kamera indeksi (0) veya aygıt yolu (/dev/video2)")
    ap.add_argument("--cikti", type=Path, default=Path("training/ham_veri/kamera"))
    ap.add_argument("--kare-sayisi", type=int, default=40, help="Her SPACE basışında kaydedilecek kare adedi")
    ap.add_argument("--gecikme", type=float, default=3.0, help="SPACE sonrası çekim öncesi bekleme süresi (sn)")
    ap.add_argument("--ayna", action="store_true", help="Kamerayı yatay eksende çevir (ayna modu)")
    ap.add_argument("--siniflar", nargs="*", default=VARSAYILAN_SINIFLAR)
    args = ap.parse_args()

    kaynak = int(args.kamera) if args.kamera.isdigit() else args.kamera
    cap = cv2.VideoCapture(kaynak)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"HATA: Kamera açılamadı: {args.kamera}")
        return 1

    idx = 0
    ayna = args.ayna
    print("Kontroller: [SPACE] Seri çekim | [n] Sonraki harf | [p] Önceki harf | [m] Ayna çevir | [q] Çıkış")

    while True:
        ok, kare = cap.read()
        if not ok:
            continue
        if ayna:
            kare = cv2.flip(kare, 1)
        h, w = kare.shape[:2]
        x1, y1, x2, y2 = roi_koordinatlari(w, h)
        sinif = args.siniflar[idx]
        harf = SINIF_TO_HARF.get(sinif, sinif) or "BOŞ/GEÇİŞ"

        gorunum = kare.copy()
        cv2.rectangle(gorunum, (x1, y1), (x2, y2), (0, 220, 120), 2)
        cv2.putText(
            gorunum,
            f"Sinif [{idx + 1}/{len(args.siniflar)}]: {sinif} ({harf}) | SPACE: cek, n/p: gec, q: cik",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 180),
            2,
        )
        cv2.imshow("Gestura - TID Veri Toplayici (Sadece ROI kaydedilir)", gorunum)
        tus = cv2.waitKey(1) & 0xFF

        if tus == ord("q"):
            break
        elif tus == ord("n"):
            idx = (idx + 1) % len(args.siniflar)
        elif tus == ord("p"):
            idx = (idx - 1) % len(args.siniflar)
        elif tus == ord("m"):
            ayna = not ayna
        elif tus == ord(" "):
            bitis = time.monotonic() + args.gecikme
            while time.monotonic() < bitis:
                ok2, kare2 = cap.read()
                if not ok2:
                    continue
                if ayna:
                    kare2 = cv2.flip(kare2, 1)
                kalan = max(0.0, bitis - time.monotonic())
                g2 = kare2.copy()
                cv2.rectangle(g2, (x1, y1), (x2, y2), (0, 220, 255), 2)
                cv2.putText(
                    g2,
                    f"HAZIRLAN ({sinif}): {kalan:.1f} sn",
                    (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 220, 255),
                    2,
                )
                cv2.imshow("Gestura - TID Veri Toplayici (Sadece ROI kaydedilir)", g2)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break

            hedef_dir = args.cikti / sinif
            hedef_dir.mkdir(parents=True, exist_ok=True)
            zaman_etiketi = int(time.time())
            for k in range(args.kare_sayisi):
                ok2, kare2 = cap.read()
                if not ok2:
                    continue
                if ayna:
                    kare2 = cv2.flip(kare2, 1)
                roi = kare2[y1:y2, x1:x2]
                roi = cv2.resize(roi, (224, 224), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(hedef_dir / f"cam_{zaman_etiketi}_{k:03d}.jpg"), roi)
                g3 = kare2.copy()
                cv2.rectangle(g3, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(
                    g3,
                    f"CEKILIYOR ({sinif}): {k + 1}/{args.kare_sayisi}",
                    (10, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow("Gestura - TID Veri Toplayici (Sadece ROI kaydedilir)", g3)
                cv2.waitKey(35)
            print(f"Kaydedildi: {sinif} -> {args.kare_sayisi} kare ({hedef_dir})")
            idx = (idx + 1) % len(args.siniflar)

    cap.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
