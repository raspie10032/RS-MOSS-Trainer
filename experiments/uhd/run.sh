#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")"
mkdir -p logs results
gpu=$1; size=$2; opt=$3; swaps=$4; label=$5; shift 5
[[ "$gpu" =~ ^[0-9]+$ && "$size" =~ ^(square|uhd|square_tiled|uhd_tiled|mixed|mix1k|lengths|transitions|captions|context|boundary|custom|small)$ && "$label" =~ ^[a-z0-9_]+$ && "$swaps" =~ ^[0-9]+$ ]]
exec 9<run.sh
flock -w 1500 9 || exit 2
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* && "$CUDA_VISIBLE_DEVICES" != *$'\n'* ]]
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTORCH_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$PWD/.triton}" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONHASHSEED=42
export TRANSFORMERS_OFFLINE=1 WANDB_DISABLED=true HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false TORCHINDUCTOR_COMPILE_THREADS=2
P="${MOSS_PYTHON:-python}"
M="${MOSS_MODELS:-$PWD/models}"
export MOSS_RUNS="${MOSS_RUNS:-$PWD/runs}"
D="$MOSS_RUNS"
[[ ! -e "results/$label.json" && ! -e "logs/$label.log" && ! -e "$D/$label" ]]
if [[ "$size" == custom ]]; then
    [[ -f "$D/custom.toml" ]] || { echo "Supply $D/custom.toml with absolute image_dir paths" >&2; exit 2; }
    export MOSS_TILE=1280 MOSS_OVERLAP=192 MOSS_LIGHT_VAE=1
fi
if [[ "$size" =~ ^(lengths|transitions|captions|context|boundary)$ ]]; then
    if [[ ! -f "$D/$size.toml" ]]; then "$P" prepare_ada_lengths.py "$size"; fi
    export MOSS_TILE=1280 MOSS_OVERLAP=192 MOSS_LIGHT_VAE=1
fi
if [[ "$size" == mix1k ]]; then
    if [[ ! -f "$D/mix1k.toml" ]]; then "$P" -m rs_moss.ada.dataset; fi
elif [[ ! -d "$D" ]]; then
    "$P" prepare.py
fi
if [[ "$size" == uhd && -f "$D/square/Altai_moss_te.npz" && ! -f "$D/uhd/Altai_moss_te.npz" ]]; then cp -n "$D/square/"*_moss_te.npz "$D/uhd/"; fi
if [[ -f "$D/$size/Altai_moss_te.npz" && -f "$D/$size/Coast_moss_te.npz" ]]; then export MOSS_CACHED=${MOSS_CACHED:-1}; fi
if [[ "$size" == *_tiled || "$size" == mixed ]]; then
    if [[ ! -f "$D/$size.toml" ]]; then "$P" tiled_dataset.py; fi
    # A new tile-only dataset may not have any text caches yet. Allow the
    # normal encoder to populate them before switching to cached-only mode.
    folders=("$size")
    if [[ "$size" == mixed ]]; then folders=(square_tiled uhd_tiled); fi
    ready=1
    for folder in "${folders[@]}"; do
        if [[ ! -f "$D/$folder/Altai_moss_te.npz" || ! -f "$D/$folder/Coast_moss_te.npz" ]]; then ready=0; fi
    done
    export MOSS_TILE=1280 MOSS_CACHED=${MOSS_CACHED:-$ready} MOSS_LIGHT_VAE=1
fi
if [[ "$size" == uhd ]]; then export MOSS_LIGHT_VAE=1; fi
if [[ "$size" == mix1k ]]; then
    export MOSS_TILE=1280 MOSS_OVERLAP=192 MOSS_LIGHT_VAE=1
    ready=1
    for folder in 1344x768 768x1344 1024x1024; do
        for name in Altai Coast; do
            if [[ ! -f "$D/mix1k/$folder/${name}_moss_te.npz" ]]; then ready=0; fi
        done
    done
    export MOSS_CACHED=${MOSS_CACHED:-$ready}
fi
export MOSS_SWAP=$swaps
ram=$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)
avail=$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)
echo "start $label $(date +%T) ram=$ram vram=$avail"
required=13900
if [[ "$opt" == boost && "${MOSS_SPLIT_REPLAY:-0}" == 1 && "${MOSS_LIMIT:-}" =~ ^[1-9][0-9]{0,4}$ ]]; then
    # Keep room outside the PyTorch allocator for CUDA and the display.
    required=$((MOSS_LIMIT + 768))
fi
(( ram >= 28000 && avail >= required )) || { echo "Need 28000 MiB available RAM and $required MiB free VRAM" >&2; exit 4; }
[[ ! -e "logs/$label.log" && ! -e "$D/$label" ]]
if [[ "${MOSS_DEVICE_STATS:-0}" == 1 ]]; then
    [[ ! -e "logs/$label.gpu.csv" ]]
    nvidia-smi -i "$gpu" --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 250 9<&- >"logs/$label.gpu.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
fi
# Preserve the smoke-test deadline, but don't kill a real custom training
# run before it has had a chance to save even one epoch.
deadline=(timeout -k 25 1700)
if [[ "$size" == custom ]]; then
    deadline=()
    for arg in "$@"; do
        if [[ "$arg" == --audit || "$arg" == --audit=* ]]; then
            deadline=(timeout -k 25 1700)
            break
        fi
    done
fi
"${deadline[@]}" "$P" -Bu train.py --mode "$opt" --dit "$M/diffusion_models/moss_image_base_bf16.safetensors" --vae "$M/vae/flux2-vae.safetensors" --text-encoder "$M/text_encoders/qwen3.5_9b_int8_convrot.safetensors" --tokenizer "${MOSS_TOKENIZER:-$M/tokenizer}" --dataset "$D/$size.toml" --output "$D/$label" "$@" >"logs/$label.log" 2>&1 || { tail -c 1350 "logs/$label.log"; exit 1; }
if [[ -f "$D/$label/audit.json" ]]; then cp "$D/$label/audit.json" "results/$label.json"; fi
tail -c 320 "logs/$label.log"
