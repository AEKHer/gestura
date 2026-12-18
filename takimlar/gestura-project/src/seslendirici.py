"""Tamamen çevrimdışı Türkçe seslendirme motoru (Piper ONNX + espeak-ng yedekli)."""

from __future__ import annotations

import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path


class CevrimdisiSeslendirici:
    """Türkçe metni arka planda (kamera FPS'ini düşürmeden) WAV'a çevirir ve çalar."""

    def __init__(
        self,
        model_dizini: Path,
        kayit_dizini: Path | None = None,
        hoparlor_cal: bool = True,
    ) -> None:
        self.model_dizini = Path(model_dizini)
        self.kayit_dizini = Path(kayit_dizini) if kayit_dizini else None
        if self.kayit_dizini:
            self.kayit_dizini.mkdir(parents=True, exist_ok=True)
        self.hoparlor_cal = hoparlor_cal

        self.piper_model = next(iter(sorted(self.model_dizini.glob("tr_TR-*.onnx"))), None)
        self.piper_bin = shutil.which("piper")
        self.espeak_bin = shutil.which("espeak-ng") or shutil.which("espeak")
        self.aplay_bin = shutil.which("aplay")

        self._kuyruk: queue.Queue[str | None] = queue.Queue()
        self._isci = threading.Thread(target=self._dongu, daemon=True)
        self._isci.start()

    @property
    def motor_adi(self) -> str:
        if self.piper_bin and self.piper_model:
            return f"piper ({self.piper_model.name})"
        if self.espeak_bin:
            return Path(self.espeak_bin).name
        return "metin-yalniz"

    def seslendir(self, metin: str) -> None:
        metin = metin.strip()
        if metin:
            self._kuyruk.put(metin)

    def kapat(self) -> None:
        self._kuyruk.put(None)
        self._isci.join(timeout=5.0)

    def wav_uret(self, metin: str, hedef_wav: Path) -> bool:
        """Verilen Türkçe metni çevrimdışı olarak WAV dosyasına yazar."""
        if self.piper_bin and self.piper_model:
            res = subprocess.run(
                [self.piper_bin, "--model", str(self.piper_model), "--output_file", str(hedef_wav)],
                input=metin.encode("utf-8"),
                capture_output=True,
                timeout=20,
            )
            if res.returncode == 0 and hedef_wav.is_file():
                return True
        if self.espeak_bin:
            res = subprocess.run(
                [self.espeak_bin, "-v", "tr", "-s", "145", "-w", str(hedef_wav), metin],
                capture_output=True,
                timeout=15,
            )
            return res.returncode == 0 and hedef_wav.is_file()
        return False

    def _dongu(self) -> None:
        sayac = 0
        while True:
            metin = self._kuyruk.get()
            if metin is None:
                break
            sayac += 1
            hedef = (
                self.kayit_dizini / f"gestura_{int(time.time())}_{sayac:03d}.wav"
                if self.kayit_dizini
                else Path(f"/tmp/gestura_tts_{sayac % 4}.wav")
            )
            try:
                if self.wav_uret(metin, hedef) and self.hoparlor_cal and self.aplay_bin:
                    subprocess.run([self.aplay_bin, "-q", str(hedef)], capture_output=True, timeout=20)
            except (OSError, subprocess.SubprocessError):
                pass
