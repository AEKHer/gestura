#!/usr/bin/env python3
"""Gestura canlı kamera uygulaması — T3 Gemstone O1 (/dev/video2) üzerinde çevrimdışı TİD -> Türkçe ses."""

from __future__ import annotations

import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from cikarim import TIDSiniflandirici, roi_koordinatlari
from kelime_tamamlayici import ZamansalKelimeAkisi
from seslendirici import CevrimdisiSeslendirici


class _MjpegDurumu:
    def __init__(self) -> None:
        self._kilit = threading.Lock()
        self._kosul = threading.Condition(self._kilit)
        self._jpeg: bytes | None = None
        self._sayac = 0

    def guncelle(self, kare_bgr) -> None:
        ok, buf = cv2.imencode(".jpg", kare_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return
        veri = buf.tobytes()
        with self._kosul:
            self._jpeg = veri
            self._sayac += 1
            self._kosul.notify_all()

    def bekle(self, son_sayac: int, timeout: float = 1.0) -> tuple[bytes | None, int]:
        with self._kosul:
            if self._sayac == son_sayac:
                self._kosul.wait(timeout=timeout)
            return self._jpeg, self._sayac


def _web_sunucusu_baslat(durum: _MjpegDurumu, port: int) -> ThreadingHTTPServer:
    sayfa_html = (
        "<!doctype html><html lang='tr'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Gestura Canlı Önizleme</title>"
        "<style>body{margin:0;background:#111;color:#eee;font-family:system-ui,sans-serif;"
        "display:flex;flex-direction:column;align-items:center;justify-content:center;min-height:100vh}"
        "img{max-width:96vw;max-height:85vh;border:2px solid #00dc78;border-radius:8px}"
        "h1{font-size:1.1rem;font-weight:500;margin:10px 0}</style></head>"
        "<body><h1>Gestura — TİD Alfabesi Canlı Çeviri</h1>"
        "<img src='/stream.mjpg' alt='Canli Kamera'></body></html>"
    ).encode("utf-8")

    class _Isleyici(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Age", "0")
                self.send_header("Cache-Control", "no-cache, private")
                self.send_header("Pragma", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                son = -1
                try:
                    while True:
                        veri, son = durum.bekle(son)
                        if veri is None:
                            continue
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(veri)}\r\n\r\n".encode("ascii")
                            + veri
                            + b"\r\n"
                        )
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
            else:
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(sayfa_html)))
                self.end_headers()
                self.wfile.write(sayfa_html)

        def log_message(self, format: str, *args) -> None:
            return

    sunucu = ThreadingHTTPServer(("0.0.0.0", port), _Isleyici)
    threading.Thread(target=sunucu.serve_forever, daemon=True).start()
    return sunucu


def _roi_gri_kucuk(roi):
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gri, (64, 64), interpolation=cv2.INTER_AREA)


def _ust_yazi_ciz(kare, x1, y1, x2, y2, olay, gecikme_ms, saglayici, akis, son_cumle, h, tam_kare: bool = False) -> None:
    sinif = olay.get("anlik_sinif", "no_gesture")
    aday_sayac = olay.get("aday_sayac", 0)
    kararlilik_kare = max(1, olay.get("kararlilik_kare", 1))
    hareket_var = bool(olay.get("hareket_var", False))
    soguma_kalan = float(olay.get("soguma_kalan_sn", 0.0))

    if olay.get("yeni_harf"):
        kutu_rengi = (0, 255, 100)
        kalinlik = 4
    elif hareket_var:
        kutu_rengi = (0, 140, 255)
        kalinlik = 2
    elif soguma_kalan > 0.0:
        kutu_rengi = (180, 180, 180)
        kalinlik = 2
    elif aday_sayac > 0 and sinif != "no_gesture":
        kutu_rengi = (0, 210, 255)
        kalinlik = 3
    else:
        kutu_rengi = (0, 220, 120)
        kalinlik = 2

    if not tam_kare:
        # Kare dışı alanı karartarak el hizalama bölgesini belirginleştir
        kare[:y1, :] //= 2
        kare[y2:, :] //= 2
        kare[y1:y2, :x1] //= 2
        kare[y1:y2, x2:] //= 2

        cv2.rectangle(kare, (x1, y1), (x2, y2), kutu_rengi, kalinlik)

        # Köşe kılavuzları (L-çizgileri)
        kose = max(18, min(36, (x2 - x1) // 10))
        kose_kal = kalinlik + 2
        for (kx, ky, dx, dy) in (
            (x1, y1, kose, kose),
            (x2, y1, -kose, kose),
            (x1, y2, kose, -kose),
            (x2, y2, -kose, -kose),
        ):
            cv2.line(kare, (kx, ky), (kx + dx, ky), kutu_rengi, kose_kal)
            cv2.line(kare, (kx, ky), (kx, ky + dy), kutu_rengi, kose_kal)

        # İnce merkez artı işareti
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.line(kare, (cx - 10, cy), (cx + 10, cy), (200, 255, 220), 1)
        cv2.line(kare, (cx, cy - 10), (cx, cy + 10), (200, 255, 220), 1)

        # Alt ilerleme çubuğu (harf kabul edilirken dolar)
        if aday_sayac > 0 and sinif != "no_gesture":
            oran = min(1.0, aday_sayac / kararlilik_kare)
            dolu_x2 = int(x1 + (x2 - x1) * oran)
            cv2.line(kare, (x1, y2), (dolu_x2, y2), (0, 255, 100), 6)

    ilerleme = ""
    if hareket_var:
        ilerleme = " [GECIS]"
    elif soguma_kalan > 0.0:
        ilerleme = " [BEKLE]"
    elif aday_sayac > 0 and sinif != "no_gesture":
        ilerleme = f" [{aday_sayac}/{kararlilik_kare}]"
    cv2.putText(
        kare,
        f"{sinif} ({olay['guven']:.2f}){ilerleme} | {gecikme_ms:.1f} ms | {saglayici}",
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Gestura canlı TİD Alfabesi -> Türkçe sesli çeviri")
    ap.add_argument("--kamera", default="/dev/video2", help="Kamera yolu (/dev/video2) veya indeksi (0)")
    ap.add_argument("--model-dizini", type=Path, default=Path(__file__).resolve().parent.parent / "model")
    ap.add_argument("--headless", action="store_true", help="SSH / ekransız mod (OpenCV penceresi açmaz)")
    ap.add_argument("--web-port", type=int, default=0, help="Canlı MJPEG web önizleme portu (ör. 8080)")
    ap.add_argument("--esik", type=float, default=0.45, help="Harf kabul güven eşiği (varsayılan: 0.45)")
    ap.add_argument("--kararlilik", type=int, default=5, help="Harf kabul için ardışık kare sayısı (varsayılan: 5)")
    ap.add_argument("--soguma", type=float, default=0.25, help="Harf kabulünden sonra soğuma süresi, sn (varsayılan: 0.25)")
    ap.add_argument("--hareket-esigi", type=float, default=10.0, help="Hareketli geçiş karesini bastırma eşiği (0=kapalı, varsayılan: 10.0)")
    ap.add_argument("--roi-oran", type=float, default=0.90, help="Kare ROI boyutu oranı (0.5-1.0, varsayılan: 0.90)")
    ap.add_argument("--tam-kare", action="store_true", help="Kare kırpmayı kapatıp tüm kamera görüntüsünü kullan")
    ap.add_argument("--tum-kelimeler", action="store_true", help="Sözlükte olmayan ham harf dizilerini de cümleye ekle")
    ap.add_argument("--ayna", action="store_true", help="Kamerayı yatay eksende çevir (ayna modu)")
    ap.add_argument("--sadece-cpu", action="store_true", help="TIDL yerine zorla CPU kullan")
    ap.add_argument("--kayit-ses", type=Path, default=None, help="Üretilen Türkçe WAV dosyalarının kaydedileceği klasör")
    ap.add_argument("--sessiz", action="store_true", help="Hoparlörden aplay çalmayı kapat")
    args = ap.parse_args()

    siniflandirici = TIDSiniflandirici(args.model_dizini, sadece_cpu=args.sadece_cpu)
    akis = ZamansalKelimeAkisi(
        siniflandirici.siniflar,
        guven_esigi=args.esik,
        kararlilik_kare=args.kararlilik,
        soguma_sn=args.soguma,
        sadece_bilinen_kelime=not args.tum_kelimeler,
    )
    seslendirici = CevrimdisiSeslendirici(
        args.model_dizini,
        kayit_dizini=args.kayit_ses,
        hoparlor_cal=not args.sessiz,
    )

    mjpeg_durum = _MjpegDurumu() if args.web_port > 0 else None
    web_sunucu = _web_sunucusu_baslat(mjpeg_durum, args.web_port) if mjpeg_durum is not None else None
    pencere_acik = (not args.headless) and (web_sunucu is None)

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
    if args.web_port > 0:
        print(f"Web önizleme: http://<gemstone-ip>:{args.web_port}/", flush=True)
    son_cumle = ""
    kare_sayac = 0
    onceki_gri = None
    t_baslangic = time.monotonic()

    try:
        while True:
            ok, kare = cap.read()
            if not ok:
                continue
            if args.ayna:
                kare = cv2.flip(kare, 1)
            h, w = kare.shape[:2]
            if args.tam_kare:
                x1, y1, x2, y2 = 0, 0, w, h
                roi = kare
            else:
                oran = max(0.5, min(1.0, args.roi_oran))
                x1, y1, x2, y2 = roi_koordinatlari(w, h, oran=oran)
                roi = kare[y1:y2, x1:x2]

            hareket_var = False
            if args.hareket_esigi > 0.0:
                simdiki_gri = _roi_gri_kucuk(roi)
                if onceki_gri is not None:
                    fark_ort = float(cv2.absdiff(simdiki_gri, onceki_gri).mean())
                    hareket_var = fark_ort >= args.hareket_esigi
                onceki_gri = simdiki_gri

            t0 = time.perf_counter()
            _, _, olasiliklar = siniflandirici.tahmin_et_bgr(roi)
            gecikme_ms = (time.perf_counter() - t0) * 1000.0
            olay = akis.guncelle(olasiliklar, hareket_var=hareket_var)
            kare_sayac += 1

            if olay["yeni_harf"]:
                print(f"[HARF] +{olay['yeni_harf'].upper()} -> tampon: {''.join(akis.harf_tamponu)}", flush=True)
            if olay["tamamlanan_kelime"]:
                print(f"[KELİME] {olay['tamamlanan_kelime']}", flush=True)
            if olay["atlanan_kelime"]:
                print(f"[ATLANDI] '{olay['atlanan_kelime']}' sözlükte yok, cümleye eklenmedi", flush=True)
            if olay["tamamlanan_cumle"]:
                son_cumle = olay["tamamlanan_cumle"]
                print(f"[CÜMLE -> SES] {son_cumle}", flush=True)
                seslendirici.seslendir(son_cumle)

            if mjpeg_durum is not None or pencere_acik:
                _ust_yazi_ciz(
                    kare, x1, y1, x2, y2, olay, gecikme_ms,
                    siniflandirici.aktif_saglayici, akis, son_cumle, h,
                    tam_kare=args.tam_kare,
                )
            if mjpeg_durum is not None:
                mjpeg_durum.guncelle(kare)
            if not pencere_acik:
                if kare_sayac % 30 == 0:
                    fps = kare_sayac / max(1e-6, time.monotonic() - t_baslangic)
                    print(
                        f"FPS={fps:.1f} | cikarim={gecikme_ms:.1f}ms | "
                        f"anlik={olay['anlik_sinif']}({olay['guven']:.2f}) | "
                        f"tampon='{''.join(akis.harf_tamponu)}'",
                        flush=True,
                    )
            else:
                cv2.imshow("Gestura - TID Alfabesi Canli Ceviri", kare)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if web_sunucu is not None:
            web_sunucu.shutdown()
        cap.release()
        if pencere_acik:
            cv2.destroyAllWindows()
        seslendirici.kapat()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
