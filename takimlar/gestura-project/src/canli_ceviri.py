#!/usr/bin/env python3
"""Gestura canlı kamera uygulaması — T3 Gemstone O1 (/dev/video2) üzerinde çevrimdışı TİD -> Türkçe ses."""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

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


_ASCII_TABLO = str.maketrans({
    "ç": "c", "Ç": "C",
    "ğ": "g", "Ğ": "G",
    "ı": "i", "İ": "I",
    "ö": "o", "Ö": "O",
    "ş": "s", "Ş": "S",
    "ü": "u", "Ü": "U",
})


def _ust_yazi_ciz(kare, x1, y1, x2, y2, olay, gecikme_ms, saglayici, akis, son_cumle, h, tam_kare: bool = False, fps: float = 0.0) -> None:
    sinif = olay.get("anlik_sinif", "no_gesture")
    aday_sayac = olay.get("aday_sayac", 0)
    kararlilik_kare = max(1, olay.get("kararlilik_kare", 1))
    hareket_var = bool(olay.get("hareket_var", False))
    soguma_kalan = float(olay.get("soguma_kalan_sn", 0.0))
    w = kare.shape[1]

    if olay.get("yeni_harf"):
        kutu_rengi = (0, 255, 100)
        kalinlik = 3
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
        # Kare dışı alanı hızlı tam sayı bölmesiyle karart
        kare[:y1, :] //= 2
        kare[y2:, :] //= 2
        kare[y1:y2, :x1] //= 2
        kare[y1:y2, x2:] //= 2

        cv2.rectangle(kare, (x1, y1), (x2, y2), kutu_rengi, 1)

        kose = max(16, min(30, (x2 - x1) // 10))
        kose_kal = kalinlik + 1
        for (kx, ky, dx, dy) in (
            (x1, y1, kose, kose),
            (x2, y1, -kose, kose),
            (x1, y2, kose, -kose),
            (x2, y2, -kose, -kose),
        ):
            cv2.line(kare, (kx, ky), (kx + dx, ky), kutu_rengi, kose_kal)
            cv2.line(kare, (kx, ky), (kx, ky + dy), kutu_rengi, kose_kal)

    # Üst ince şerit (native 4:3, hızlı, sıfır resize/PIL)
    kare[:32, :] //= 2
    if hareket_var:
        sol_yazi = "GECIS"
    elif soguma_kalan > 0.0:
        sol_yazi = "BEKLE"
    elif aday_sayac > 0 and sinif != "no_gesture":
        sol_yazi = f"{sinif.upper()} ({int(olay['guven'] * 100)}%) [{aday_sayac}/{kararlilik_kare}]"
    else:
        sol_yazi = f"{sinif.upper()} ({int(olay['guven'] * 100)}%)" if sinif != "no_gesture" else "EL BEKLENIYOR"

    cv2.putText(kare, sol_yazi, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (129, 217, 16), 2, cv2.LINE_AA)
    saglayici_kisa = "TIDL" if "TIDL" in saglayici else ("CPU" if "CPU" in saglayici else saglayici[:10])
    sag_yazi = f"{fps:.1f} FPS | {gecikme_ms:.1f} ms | {saglayici_kisa}"
    (sag_w, _), _ = cv2.getTextSize(sag_yazi, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.putText(
        kare,
        sag_yazi,
        (w - sag_w - 12, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (215, 220, 225),
        1,
        cv2.LINE_AA,
    )

    # Alt altyazı bandı (640x480 içine yerleşir; 4:3 oranı bozulmaz, beyaz şerit çıkmaz)
    panel_y = h - 72
    if aday_sayac > 0 and sinif != "no_gesture":
        oran = min(1.0, aday_sayac / kararlilik_kare)
        cv2.line(kare, (0, panel_y - 2), (int(w * oran), panel_y - 2), (0, 255, 100), 4)

    kare[panel_y:, :] = (20, 16, 13)
    cv2.line(kare, (0, panel_y), (w, panel_y), (65, 60, 52), 1)

    kelime = "".join(akis.harf_tamponu).upper().translate(_ASCII_TABLO) or "-"
    if akis.kelime_tamponu:
        cumle_etiket = "CUMLE:"
        cumle_metin = " ".join(akis.kelime_tamponu).translate(_ASCII_TABLO)
    elif son_cumle:
        cumle_etiket = "SES:"
        cumle_metin = son_cumle.translate(_ASCII_TABLO)
    else:
        cumle_etiket = "CUMLE:"
        cumle_metin = "-"

    cv2.putText(kare, "KELIME:", (14, panel_y + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (165, 155, 145), 1, cv2.LINE_AA)
    cv2.putText(kare, kelime, (96, panel_y + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (129, 217, 16), 2, cv2.LINE_AA)

    cv2.putText(kare, cumle_etiket, (14, panel_y + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (165, 155, 145), 1, cv2.LINE_AA)
    cv2.putText(kare, cumle_metin[:44], (96, panel_y + 59), cv2.FONT_HERSHEY_SIMPLEX, 0.66, (250, 246, 242), 2, cv2.LINE_AA)


def _ekran_cozunurlugu_al(ekran_arg: str) -> tuple[int, int]:
    """Ekran çözünürlüğünü --ekran argümanından veya xrandr'dan okur (varsayılan: 1280x1024)."""
    if ekran_arg:
        eslesme = re.fullmatch(r"(\d+)[xX](\d+)", ekran_arg.strip())
        if eslesme:
            return int(eslesme.group(1)), int(eslesme.group(2))
    try:
        cikti = subprocess.check_output(
            ["xrandr", "--current"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        eslesme = re.search(r"current\s+(\d+)\s*x\s*(\d+)", cikti)
        if eslesme:
            return int(eslesme.group(1)), int(eslesme.group(2))
    except Exception:
        pass
    return 1280, 1024


def _imlec_gizle(ekran_w: int, ekran_h: int) -> subprocess.Popen | None:
    """Tam ekran sunumda fare imlecini gizler (unclutter veya xdotool varsa)."""
    unclutter = shutil.which("unclutter")
    if unclutter:
        try:
            return subprocess.Popen(
                [unclutter, "-idle", "0", "-root"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            pass
    xdotool = shutil.which("xdotool")
    if xdotool:
        try:
            subprocess.run(
                [xdotool, "mousemove", str(ekran_w), str(ekran_h)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=1.5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Gestura canlı TİD Alfabesi -> Türkçe sesli çeviri")
    ap.add_argument("--kamera", default="/dev/video2", help="Kamera yolu (/dev/video2) veya indeksi (0)")
    ap.add_argument("--model-dizini", type=Path, default=Path(__file__).resolve().parent.parent / "model")
    ap.add_argument("--headless", action="store_true", help="SSH / ekransız mod (OpenCV penceresi açmaz)")
    ap.add_argument("--pencere", action="store_true", help="OpenCV ekranını tam ekran yerine pencere modunda aç")
    ap.add_argument("--ekran", default="", help="Tam ekran çözünürlüğü (ör. 1280x1024, boşsa otomatik)")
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
    pencere_adi = "Gestura - TID Alfabesi Canli Ceviri"
    tam_ekran = not args.pencere
    ekran_w, ekran_h = _ekran_cozunurlugu_al(args.ekran) if pencere_acik else (640, 480)
    imlec_sureci = None
    if pencere_acik:
        cv2.namedWindow(pencere_adi, cv2.WINDOW_NORMAL)
        if tam_ekran:
            cv2.resizeWindow(pencere_adi, ekran_w, ekran_h)
            cv2.setWindowProperty(pencere_adi, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            imlec_sureci = _imlec_gizle(ekran_w, ekran_h)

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
    if pencere_acik and tam_ekran:
        print(f"Tam ekran çözünürlüğü: {ekran_w}x{ekran_h}", flush=True)
    if args.web_port > 0:
        print(f"Web önizleme: http://<gemstone-ip>:{args.web_port}/", flush=True)
    son_cumle = ""
    kare_sayac = 0
    onceki_gri = None
    ekran_tuval = np.full((ekran_h, ekran_w, 3), (20, 16, 13), dtype=np.uint8) if pencere_acik else None
    t_baslangic = time.monotonic()
    t_onceki = t_baslangic
    fps_anlik = 0.0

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
            t_simdi = time.monotonic()
            dt = t_simdi - t_onceki
            t_onceki = t_simdi
            if dt > 1e-4:
                anlik = 1.0 / dt
                fps_anlik = anlik if fps_anlik == 0.0 else (0.15 * anlik + 0.85 * fps_anlik)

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
                    fps=fps_anlik,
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
                gosterilecek = kare
                if tam_ekran and ekran_tuval is not None and ekran_w > w and ekran_h > h:
                    olcek = min(ekran_w / w, ekran_h / h)
                    yeni_w = int(w * olcek)
                    yeni_h = int(h * olcek)
                    of_x = (ekran_w - yeni_w) // 2
                    of_y = (ekran_h - yeni_h) // 2
                    ekran_tuval[of_y : of_y + yeni_h, of_x : of_x + yeni_w] = cv2.resize(
                        kare, (yeni_w, yeni_h), interpolation=cv2.INTER_NEAREST
                    )
                    gosterilecek = ekran_tuval
                cv2.imshow(pencere_adi, gosterilecek)
                tus = cv2.waitKey(1) & 0xFF
                if tus in (ord("q"), 27):
                    break
                if tus == ord("f"):
                    tam_ekran = not tam_ekran
                    cv2.setWindowProperty(
                        pencere_adi,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN if tam_ekran else cv2.WINDOW_NORMAL,
                    )
    except KeyboardInterrupt:
        pass
    finally:
        if imlec_sureci is not None:
            imlec_sureci.terminate()
        if web_sunucu is not None:
            web_sunucu.shutdown()
        cap.release()
        if pencere_acik:
            cv2.destroyAllWindows()
        seslendirici.kapat()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
