#!/usr/bin/env bash
# One-shot bootstrap for a Vast.ai (or any CUDA Linux) box.
# Branch: cloud-cuda
#
# Recommended Vast template: "PyTorch (cuDNN Devel)" — CUDA 12.4+, Ubuntu 22.04.
# Recommended GPU: RTX 4090 (24 GB). A100 80GB also works.
#
# Usage on the rental:
#   git clone <repo> bsgal && cd bsgal
#   git checkout cloud-cuda
#   bash setup_vast.sh
#
# After it finishes, the pool JSON lands at output/LVIS_instance_pools.json.
# Pull it back with: scp -P <port> root@<host>:/workspace/bsgal/output/LVIS_instance_pools.json .

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

# --- 1. uv -----------------------------------------------------------------
if ! command -v uv >/dev/null 2>&1; then
    echo ">> installing uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# --- 2. python deps --------------------------------------------------------
# uv.lock from the ROCm branch will not resolve here; regenerate.
rm -f uv.lock
echo ">> uv sync (CUDA torch, detectron2, lvis-api, instaboostfast, ...)"
uv sync
# shellcheck disable=SC1091
source .venv/bin/activate

echo ">> installing generation extras (diffusers, transformers, accelerate)"
uv pip install diffusers transformers accelerate
# xformers is best-effort: Blackwell (RTX 50 series) wheels may lag torch
# releases. If install fails, text2im.py falls back to AttnProcessor.
echo ">> installing xformers (best effort — fallback exists in text2im.py)"
uv pip install xformers || echo "   xformers install failed — proceeding with AttnProcessor fallback"

# --- 3. LVIS train annotations --------------------------------------------
mkdir -p datasets/lvis
if [[ ! -f datasets/lvis/lvis_v1_train.json ]]; then
    echo ">> downloading lvis_v1_train.json (~1.4 GB compressed)"
    (
        cd datasets/lvis
        curl -L --retry 5 --retry-delay 5 -o lvis_v1_train.json.zip \
            "https://s3-us-west-2.amazonaws.com/dl.fbaipublicfiles.com/LVIS/lvis_v1_train.json.zip"
        unzip -o lvis_v1_train.json.zip
        rm lvis_v1_train.json.zip
    )
else
    echo ">> lvis_v1_train.json already present"
fi

# --- 4. run pipeline -------------------------------------------------------
# Tuned for 24 GB VRAM (4090). Bump GEN_BATCH/SEG_BATCH on 80 GB cards.
echo ">> launching build_instance_pool.sh (full LVIS, SAMPLES=100)"
NUM_CATS=full \
SAMPLES="${SAMPLES:-100}" \
GEN_BATCH="${GEN_BATCH:-8}" \
SEG_BATCH="${SEG_BATCH:-16}" \
    bash build_instance_pool.sh
