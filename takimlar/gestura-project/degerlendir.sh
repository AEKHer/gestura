#!/usr/bin/env bash
# Gestura jüri değerlendirme betiği (internetsiz çalışır).
set -euo pipefail

python3 "$TAKIM_DIZINI/src/degerlendir.py" \
  --test-seti "$TEST_SETI" \
  --model-dizini "$TAKIM_DIZINI/model" \
  --sonuc "$CIKTI_DIZINI/sonuc.json"
