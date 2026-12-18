"""Türk İşaret Dili (TİD) Parmak Alfabesi sınıf tanımları ve eşlemeleri."""

from __future__ import annotations

import unicodedata

NO_GESTURE = "no_gesture"

# Klasör / dosya adlarında kontrol.py (^[a-z0-9_-]+$) kuralına uyması için
# Türkçe karakterli harf adları ASCII-güvenli kodlara eşlenir.
SINIF_TO_HARF: dict[str, str] = {
    "a": "A",
    "b": "B",
    "c": "C",
    "ch": "Ç",
    "d": "D",
    "e": "E",
    "f": "F",
    "g": "G",
    "gh": "Ğ",
    "h": "H",
    "i": "I",
    "ii": "İ",
    "j": "J",
    "k": "K",
    "l": "L",
    "m": "M",
    "n": "N",
    "o": "O",
    "oo": "Ö",
    "p": "P",
    "r": "R",
    "s": "S",
    "sh": "Ş",
    "t": "T",
    "u": "U",
    "uu": "Ü",
    "v": "V",
    "y": "Y",
    "z": "Z",
    NO_GESTURE: "",
}

HAM_AD_ESLEME: dict[str, str] = {
    "ç": "ch",
    "Ç": "ch",
    "C_": "ch",
    "c_": "ch",
    "ğ": "gh",
    "Ğ": "gh",
    "ı": "i",
    "I": "i",
    "İ": "ii",
    "ö": "oo",
    "Ö": "oo",
    "ş": "sh",
    "Ş": "sh",
    "ü": "uu",
    "Ü": "uu",
    "none": NO_GESTURE,
    "nothing": NO_GESTURE,
    "bos": NO_GESTURE,
    "background": NO_GESTURE,
    "no_gesture": NO_GESTURE,
}


def sinif_adini_normallestir(ham_ad: str) -> str | None:
    """Klasör adını kontrol.py uyumlu ASCII sınıf adına dönüştürür."""
    ad = ham_ad.strip()
    if not ad:
        return None
    if ad in HAM_AD_ESLEME:
        return HAM_AD_ESLEME[ad]
    kucuk = ad.lower()
    if kucuk in HAM_AD_ESLEME:
        return HAM_AD_ESLEME[kucuk]
    if kucuk in SINIF_TO_HARF:
        return kucuk
    # Unicode birleşik karakterleri temizle
    norm = unicodedata.normalize("NFKD", kucuk)
    sade = "".join(c for c in norm if not unicodedata.combining(c))
    if sade in SINIF_TO_HARF:
        return sade
    return None
