#!/usr/bin/env bash
# End-to-end pipeline: LVIS subset -> SD generation -> U2Net segmentation
# -> filtered instance pool JSON -> wired into BSGAL_R50.yaml.
#
# Tuned defaults for AMD Radeon RX 7600S (8 GB VRAM, gfx1102, ROCm).
# Each stage is idempotent: rerun and it skips finished stages.
#
# Override defaults via env vars:
#   NUM_CATS=10 SAMPLES=20 GEN_BATCH=2 SEG_BATCH=4 ./build_instance_pool.sh
#   NUM_CATS=full ./build_instance_pool.sh   # use full LVIS (1203 cats)

set -euo pipefail

NUM_CATS="${NUM_CATS:-5}"
SAMPLES="${SAMPLES:-8}"
GEN_BATCH="${GEN_BATCH:-2}"
SEG_BATCH="${SEG_BATCH:-4}"

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

OUT="$ROOT/output"
GEN_DIR="$OUT/LVIS_gen_FG"
SEG_DIR="$OUT/LVIS_gen_FG_segs"
POOL_JSON="$OUT/LVIS_instance_pools.json"
MODELS_DIR="$ROOT/models"
U2_W="$MODELS_DIR/u2net.pth"
CONFIG="$ROOT/configs/BSGAL/BSGAL_R50.yaml"

if [[ "$NUM_CATS" == "full" ]]; then
    CAT_JSON="$ROOT/datasets/lvis/lvis_v1_train.json"
else
    CAT_JSON="$ROOT/datasets/lvis/lvis_v1_train_smoke${NUM_CATS}.json"
fi

mkdir -p "$OUT" "$MODELS_DIR" "$GEN_DIR" "$SEG_DIR"

if [[ -f "$ROOT/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$ROOT/.venv/bin/activate"
fi

# GPU runtime: detect ROCm vs CUDA and pin to one device either way.
if command -v rocm-smi >/dev/null 2>&1; then
    unset HSA_OVERRIDE_GFX_VERSION
    export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
    echo "  HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES (ROCm)"
else
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES (CUDA)"
fi
export DETECTRON2_DATASETS="${DETECTRON2_DATASETS:-$ROOT/datasets}"

echo "=== config ==="
echo "  NUM_CATS=$NUM_CATS  SAMPLES=$SAMPLES  GEN_BATCH=$GEN_BATCH  SEG_BATCH=$SEG_BATCH"
echo "  CAT_JSON=$CAT_JSON"
echo "  GEN_DIR=$GEN_DIR"
echo "  SEG_DIR=$SEG_DIR"
echo "  POOL_JSON=$POOL_JSON"
echo

# ---------------------------------------------------------------------------
# [0] Build LVIS category subset (skipped for NUM_CATS=full)
# ---------------------------------------------------------------------------
if [[ "$NUM_CATS" != "full" && ! -f "$CAT_JSON" ]]; then
    echo ">> [0] subsetting LVIS to $NUM_CATS categories -> $CAT_JSON"
    python - "$NUM_CATS" "$CAT_JSON" <<'PY'
import json, sys
n = int(sys.argv[1])
out = sys.argv[2]
src = "datasets/lvis/lvis_v1_train.json"
d = json.load(open(src))
d["categories"] = d["categories"][:n]
json.dump(d, open(out, "w"))
print("wrote", n, "categories to", out)
PY
else
    echo ">> [0] category file ready: $CAT_JSON"
fi

# ---------------------------------------------------------------------------
# [1] Stable Diffusion image generation
# ---------------------------------------------------------------------------
if [[ ! -f "$GEN_DIR/results.json" ]]; then
    echo ">> [1] generating images via SD (batch=$GEN_BATCH, samples=$SAMPLES)"
    python generation/text2im.py \
        --model diffusers \
        --batchsize "$GEN_BATCH" \
        --samples "$SAMPLES" \
        --category_file "$CAT_JSON" \
        --output_dir "$GEN_DIR"
else
    echo ">> [1] generation already done ($GEN_DIR/results.json exists)"
fi

# ---------------------------------------------------------------------------
# [2a] Download U2Net weights
# ---------------------------------------------------------------------------
if [[ ! -f "$U2_W" || $(stat -c%s "$U2_W" 2>/dev/null || echo 0) -lt 100000000 ]]; then
    echo ">> [2a] downloading u2net.pth -> $U2_W"
    # HF mirror; curl resumes partial downloads via -C -
    curl -L --retry 5 --retry-delay 5 -C - \
        -o "$U2_W" \
        "https://huggingface.co/lilpotat/pytorch3d/resolve/main/u2net.pth"
    sz=$(stat -c%s "$U2_W")
    if [[ $sz -lt 100000000 ]]; then
        echo "u2net.pth download incomplete ($sz bytes); rerun the script to resume" >&2
        exit 1
    fi
else
    echo ">> [2a] u2net.pth present ($U2_W)"
fi

# ---------------------------------------------------------------------------
# [2b] Segmentation via reseg.py with U2Net
# ---------------------------------------------------------------------------
if [[ ! -f "$SEG_DIR/U2Net/results.json" ]]; then
    echo ">> [2b] running reseg.py (U2Net, batch=$SEG_BATCH, samples=$SAMPLES)"
    (
        cd segment_methods
        U2NET_WEIGHTS="$U2_W" python reseg.py \
            --input_dir "$GEN_DIR" \
            --output_dir "$SEG_DIR" \
            --seg_method U2Net \
            --batch_size "$SEG_BATCH" \
            --samples "$SAMPLES"
    )
else
    echo ">> [2b] reseg already done ($SEG_DIR/U2Net/results.json exists)"
fi

# ---------------------------------------------------------------------------
# [3] Build filtered instance pool JSON
# ---------------------------------------------------------------------------
if [[ ! -f "$POOL_JSON" ]]; then
    echo ">> [3] building instance pool -> $POOL_JSON"
    python segment_methods/clean_pool.py \
        --input_dir "$SEG_DIR" \
        --image_dir "$GEN_DIR" \
        --output_file "$POOL_JSON" \
        --min_clip 21 \
        --min_area 0.05 \
        --max_area 0.95 \
        --tolerance 1
else
    echo ">> [3] pool already built ($POOL_JSON)"
fi

# ---------------------------------------------------------------------------
# [4] Wire INST_POOL_PATH into BSGAL_R50.yaml
# ---------------------------------------------------------------------------
echo ">> [4] wiring INST_POOL_PATH in $CONFIG"
python - "$CONFIG" "$POOL_JSON" <<'PY'
import re, sys
path, pool = sys.argv[1], sys.argv[2]
src = open(path).read()
new = re.sub(r'INST_POOL_PATH:\s*".*"', f'INST_POOL_PATH: "{pool}"', src)
if new != src:
    open(path, "w").write(new)
    print("updated INST_POOL_PATH ->", pool)
else:
    print("INST_POOL_PATH already set or pattern not found")
PY

echo
echo "=== done ==="
echo "instance pool: $POOL_JSON"
echo "categories included:"
python -c "import json; d=json.load(open('$POOL_JSON')); print('  total cat ids in pool:', len(d)); print('  example entry counts:', {k: len(v) for k,v in list(d.items())[:5]})"
