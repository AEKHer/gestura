#!/usr/bin/env python3
"""Gestura canlı kamera uygulaması — T3 Gemstone O1 (/dev/video2) üzerinde çevrimdışı TİD -> Türkçe ses."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from cikarim import TIDSiniflandirici, roi_koordinatlari
from kelime_tamamlayici import ZamansalKelimeAkisi
from seslendirici import CevrimdisiSeslendirici


def main() -> int:
    ap = argparse.ArgumentParser(description="Gestura canlı TİD Alfabesi -> Türkçe sesli çeviri")
    ap.add_argument("--kamera", default="/dev/video2", help="Kamera yolu (/dev/video2) veya indeksi (0)")
    ap.add_argument("--model-dizini", type=Path, default=Path(__file__).resolve().parent.parent / "model")
    ap.add_argument("--headless", action="store_true", help="SSH / ekransız mod (OpenCV penceresi açmaz)")
    ap.add_argument("--sadece-cpu", action="store_true", help="TIDL yerine zorla CPU kullan")
    ap.add_argument("--kayit-ses", type=Path, default=None, help="Üretilen Türkçe WAV dosyalarının kaydedileceği klasör")
    ap.add_argument("--sessiz", action="store_true", help="Hoparlörden aplay çalmayı kapat")
    args = ap.parse_args()

    siniflandirici = TIDSiniflandirici(args.model_dizini, sadece_cpu=args.sadece_cpu)
    akis = ZamansalKelimeAkisi(siniflandirici.siniflar)
    seslendirici = CevrimdisiSeslendirici(
        args.model_dizini,
        kayit_dizini=args.kayit_ses,
        hoparlor_cal=not args.sessiz,
    )

    kaynak = int(args.kamera) if args.kamera.isdigit() else args.kamera
    cap = cv2.VideoCapture(kaynak)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    if not cap.isOpened():
        print(f"HATA: Kamera açılamadı: {args.kamera}")
        seslendirici.kapat()
        return 1

    print(f"Gestura başladı | Sağlayıcı: {siniflandirici.aktif_saglayici} | TTS: {seslendirici.motor_adi}")
    son_cumle = ""
    kare_sayac = 0
    t_baslangic = time.monotonic()

    try:
        while True:
            ok, kare = cap.read()
            if not ok:
                continue
            h, w = kare.shape[:2]
            x1, y1, x2, y2 = roi_koordinatlari(w, h)
            roi = kare[y1:y2, x1:x2]

            t0 = time.perf_counter()
            _, _, olasiliklar = siniflandirici.tahmin_et_bgr(roi)
            gecikme_ms = (time.perf_counter() - t0) * 1000.0
            olay = akis.guncelle(olasiliklar)
            kare_sayac += 1

            if olay["yeni_harf"]:
                print(f"[HARF] +{olay['yeni_harf'].upper()} -> tampon: {''.join(akis.harf_tamponu)}", flush=True)
            if olay["tamamlanan_kelime"]:
                print(f"[KELİME] {olay['tamamlanan_kelime']}", flush=True)
            if olay["tamamlanan_cumle"]:
                son_cumle = olay["tamamlanan_cumle"]
                print(f"[CÜMLE -> SES] {son_cumle}", flush=True)
                seslendirici.seslendir(son_cumle)

            if args.headless:
                if kare_sayac % 30 == 0:
                    fps = kare_sayac / max(1e-6, time.monotonic() - t_baslangic)
                    print(
                        f"FPS={fps:.1f} | cikarim={gecikme_ms:.1f}ms | "
                        f"anlik={olay['anlik_sinif']}({olay['guven']:.2f}) | "
                        f"tampon='{''.join(akis.harf_tamponu)}'",
                        flush=True,
                    )
            else:
                cv2.rectangle(kare, (x1, y1), (x2, y2), (0, 220, 120), 2)
                cv2.putText(
                    kare,
                    f"{olay['anlik_sinif']} ({olay['guven']:.2f}) | {gecikme_ms:.1f} ms | {siniflandirici.aktif_saglayici}",
                    (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 180),
                    2,
                )
                cv2.putText(
                    kare,
                    f"Kelime: {''.join(akis.harf_tamponu)} | Cumle: {' '.join(akis.kelime_tamponu)}",
                    (10, h - 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )
                if son_cumle:
                    cv2.putText(
                        kare,
                        f"Seslendirilen: {son_cumle}",
                        (10, h - 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 220, 255),
                        2,
                    )
                cv2.imshow("Gestura - TID Alfabesi Canli Ceviri", kare)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()
        seslendirici.kapat()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
