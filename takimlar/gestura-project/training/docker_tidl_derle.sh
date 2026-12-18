#!/usr/bin/env bash
# x86_64 PC üzerinde TI edgeai-tidl-tools (SDK 11_00_06_00, SOC=am67a, netVersion=0x20250429) ile ONNX -> TIDL derlemesi.
# T3 Gemstone O1 t3-edgeai-firmware 11.0.1 C7x çekirdeği 0x20250429 bekler.
set -euo pipefail

TAKIM_DIZINI="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TIDL_REL="11_00_06_00"
IMAGE_NAME="gestura-tidl-am67a:11.0.06"
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
  echo "AM67A TIDL derleyici imajı oluşturuluyor ($IMAGE_NAME, REL=$TIDL_REL)..."
  if docker image inspect "gestura-tidl-am67a:11.0" >/dev/null 2>&1; then
    docker build -t "$IMAGE_NAME" - <<EOF
FROM gestura-tidl-am67a:11.0
ENV REL=${TIDL_REL}
RUN rm -rf /opt/edgeai-tidl-tools/tools/AM67A/tidl_tools && \
    mkdir -p /opt/edgeai-tidl-tools/tools/AM67A && \
    cd /opt/edgeai-tidl-tools/tools/AM67A && \
    wget --quiet "https://software-dl.ti.com/jacinto7/esd/tidl-tools/${TIDL_REL}/TIDL_TOOLS/AM67A/tidl_tools.tar.gz" && \
    tar -xzf tidl_tools.tar.gz && rm -f tidl_tools.tar.gz && \
    python3 -m pip install --no-cache-dir --force-reinstall \
      "https://software-dl.ti.com/jacinto7/esd/tidl-tools/${TIDL_REL}/OSRT_TOOLS/X86_64_LINUX/UBUNTU_22_04/onnxruntime_tidl-1.15.0-cp310-cp310-linux_x86_64.whl"
EOF
  else
    docker build -t "$IMAGE_NAME" - <<EOF
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
ENV SOC=am67a
ENV TIDL_TOOLS_TYPE=CPU
ENV REL=${TIDL_REL}
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv git curl wget ca-certificates \
    unzip tar xz-utils libgl1 libglib2.0-0 libgomp1 libprotobuf-dev && \
    rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch rel_11_00 https://github.com/TexasInstruments/edgeai-tidl-tools.git /opt/edgeai-tidl-tools
WORKDIR /opt/edgeai-tidl-tools
RUN sed -i "s/^REL=.*/REL=${TIDL_REL}/" setup.sh && \
    bash -c 'export SOC=am67a TIDL_TOOLS_TYPE=CPU; set +u; source ./setup.sh --skip_cpp_deps --skip_data --skip_model_optimizer'
RUN python3 -m pip install --no-cache-dir opencv-python-headless==4.10.0.84
EOF
  fi
fi

echo "AM67A TIDL derleme başlatılıyor: $TAKIM_DIZINI/model/tid_alfabe.onnx"
docker run --rm \
  --shm-size=2g \
  -v "$TAKIM_DIZINI:/work" \
  -w /work \
  -e SOC=am67a \
  -e TIDL_TOOLS_TYPE=CPU \
  -e HOST_UID="$HOST_UID" \
  -e HOST_GID="$HOST_GID" \
  "$IMAGE_NAME" \
  bash -c '
    set -eo pipefail
    export TIDL_TOOLS_PATH="$(find /opt/edgeai-tidl-tools/tools/AM67A -maxdepth 2 -name tidl_tools -type d | head -n 1)"
    if [ -z "$TIDL_TOOLS_PATH" ]; then
      export TIDL_TOOLS_PATH="$(find /opt/edgeai-tidl-tools -maxdepth 4 -name tidl_tools -type d | head -n 1)"
    fi
    export LD_LIBRARY_PATH="${TIDL_TOOLS_PATH}:${LD_LIBRARY_PATH:-}"
    echo "TIDL_TOOLS_PATH=$TIDL_TOOLS_PATH"
    python3 training/tidl_derle.py --model model/tid_alfabe.onnx --kalibrasyon training/veri/calib --cikti model/tidl_artifacts --tensor-bits 8
    rm -rf /work/model/tidl_artifacts/tempDir
    chown -R "$HOST_UID:$HOST_GID" /work/model/tidl_artifacts
  '
