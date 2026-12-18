"""Zamansal kararlılık filtresi, no_gesture sınır algılayıcı ve Türkçe kelime/cümle tamamlayıcı."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

NO_GESTURE = "no_gesture"

SINIF_TO_HARF: dict[str, str] = {
    "a": "a", "b": "b", "c": "c", "ch": "ç", "d": "d", "e": "e",
    "f": "f", "g": "g", "gh": "ğ", "h": "h", "i": "i", "ii": "i",
    "j": "j", "k": "k", "l": "l", "m": "m", "n": "n", "o": "o",
    "oo": "ö", "p": "p", "r": "r", "s": "s", "sh": "ş", "t": "t",
    "u": "u", "uu": "ü", "v": "v", "y": "y", "z": "z",
    NO_GESTURE: "",
}

DIAKRITIK_SADE = str.maketrans("çğıİöşüÇĞÖŞÜ", "cgiiösuCGOSU".replace("ö", "o"))


def ascii_anahtar(kelime: str) -> str:
    """Türkçe noktalı harfleri statik TİD karşılıklarına indirger."""
    tablo = str.maketrans({
        "ç": "c", "ğ": "g", "ı": "i", "İ": "i", "I": "i",
        "ö": "o", "ş": "s", "ü": "u",
        "Ç": "c", "Ğ": "g", "Ö": "o", "Ş": "s", "Ü": "u",
    })
    return kelime.translate(tablo).lower()


class TurkceKelimeTamamlayici:
    """Statik TİD harf dizisini Türkçe sözlükle noktalı harflere (ç,ğ,ı,i,ö,ş,ü) tamamlar."""

    def __init__(self, sozluk_yolu: Path | None = None) -> None:
        if sozluk_yolu is None:
            sozluk_yolu = Path(__file__).resolve().parent / "turkce_sozluk.txt"
        self.esleme: dict[str, str] = {}
        if sozluk_yolu.is_file():
            for satir in sozluk_yolu.read_text(encoding="utf-8").splitlines():
                kelime = satir.strip().lower()
                if kelime:
                    anahtar = ascii_anahtar(kelime)
                    # Sözlükte üstte yer alan daha sık kelime önceliklidir
                    self.esleme.setdefault(anahtar, kelime)

    def tamamla(self, ham_kelime: str) -> str:
        anahtar = ascii_anahtar(ham_kelime.strip())
        if not anahtar:
            return ""
        if anahtar in self.esleme:
            return self.esleme[anahtar]
        # Basit son ek soyma (ör. "su" + "lar", "ev" + "de")
        for ek in ("lar", "ler", "dan", "den", "tan", "ten", "da", "de", "ta", "te", "im", "um", "in"):
            if len(anahtar) > len(ek) + 2 and anahtar.endswith(ek):
                kok = anahtar[: -len(ek)]
                if kok in self.esleme:
                    return self.esleme[kok] + ek
        return ham_kelime.lower()


class ZamansalKelimeAkisi:
    """Kare bazlı olasılıkları EMA ile yumuşatıp harf -> kelime -> cümle üretir."""

    def __init__(
        self,
        siniflar: list[str],
        ema_alfa: float = 0.45,
        guven_esigi: float = 0.72,
        kararlilik_kare: int = 8,
        kelime_bosluk_sn: float = 1.2,
        cumle_bosluk_sn: float = 2.6,
        tamamlayici: TurkceKelimeTamamlayici | None = None,
    ) -> None:
        self.siniflar = siniflar
        self.ema_alfa = ema_alfa
        self.guven_esigi = guven_esigi
        self.kararlilik_kare = kararlilik_kare
        self.kelime_bosluk_sn = kelime_bosluk_sn
        self.cumle_bosluk_sn = cumle_bosluk_sn
        self.tamamlayici = tamamlayici or TurkceKelimeTamamlayici()

        self._ema: np.ndarray | None = None
        self._aday_sinif: str | None = None
        self._aday_sayac = 0
        self._son_eklenen: str | None = None
        self._no_gesture_baslangic: float | None = None

        self.harf_tamponu: list[str] = []
        self.kelime_tamponu: list[str] = []

    def guncelle(self, olasiliklar: np.ndarray, simdi: float | None = None) -> dict:
        """Yeni kare olasılıklarını işler; tamamlanan kelime/cümle bilgisini döndürür."""
        t = time.monotonic() if simdi is None else simdi
        if self._ema is None:
            self._ema = olasiliklar.astype(np.float32).copy()
        else:
            self._ema = self.ema_alfa * olasiliklar + (1.0 - self.ema_alfa) * self._ema

        idx = int(np.argmax(self._ema))
        sinif = self.siniflar[idx]
        guven = float(self._ema[idx])

        olay = {
            "anlik_sinif": sinif,
            "guven": guven,
            "yeni_harf": None,
            "tamamlanan_kelime": None,
            "tamamlanan_cumle": None,
        }

        if sinif == NO_GESTURE or guven < self.guven_esigi:
            self._aday_sinif = None
            self._aday_sayac = 0
            self._son_eklenen = None
            if self._no_gesture_baslangic is None:
                self._no_gesture_baslangic = t
            bekleme = t - self._no_gesture_baslangic
            if self.harf_tamponu and bekleme >= self.kelime_bosluk_sn:
                kelime = self.tamamlayici.tamamla("".join(self.harf_tamponu))
                self.harf_tamponu.clear()
                if kelime:
                    self.kelime_tamponu.append(kelime)
                    olay["tamamlanan_kelime"] = kelime
            if self.kelime_tamponu and bekleme >= self.cumle_bosluk_sn:
                cumle = " ".join(self.kelime_tamponu).capitalize() + "."
                self.kelime_tamponu.clear()
                olay["tamamlanan_cumle"] = cumle
            return olay

        # Geçerli harf sinyali geldi
        self._no_gesture_baslangic = None
        if sinif == self._aday_sinif:
            self._aday_sayac += 1
        else:
            self._aday_sinif = sinif
            self._aday_sayac = 1

        if self._aday_sayac >= self.kararlilik_kare and sinif != self._son_eklenen:
            harf = SINIF_TO_HARF.get(sinif, "")
            if harf:
                self.harf_tamponu.append(harf)
                self._son_eklenen = sinif
                olay["yeni_harf"] = harf

        return olay
