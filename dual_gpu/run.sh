#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 7 || ( $1 != anima && $1 != moss ) ]]; then
    echo "Usage: bash run.sh anima|moss MODEL TE VAE DATASET_TOML NEW_RUN_DIR GROUPS" >&2
    exit 2
fi
root=$(cd "$(dirname "$0")" && pwd)
model=$(realpath -e "$2")
te=$(realpath -e "$3")
vae=$(realpath -e "$4")
dataset=$(realpath -e "$5")
out=$(realpath -m "$6")
[[ $7 =~ ^[1-9][0-9]*$ ]] || { echo 'Expected a positive group count' >&2; exit 2; }
cd "$root/.runtime/$1"
host=(--cpu-adamw)
if grep -qw avx512bw /proc/cpuinfo && grep -qw avx512f /proc/cpuinfo; then
    host+=(--host-avx512)
fi
if [[ $1 == anima ]]; then
    launch=("$root/anima_boost/fusion_train.py" --lossy --group-size 7)
    opts=(--network_module networks.lora_anima --network_dim 128 --network_alpha 64
          --qwen3 "$te" --qwen_image_vae_2d --vae_disable_cache --blocks_to_swap 0
          --timestep_sampling sigmoid --weighting_scheme uniform)
else
    launch=("$root/moss_ada/fusion.py" --nvfp4-dx --group-size 4)
    opts=(--network_module networks.lora_generic --network_dim 32 --network_alpha 16
          --text_encoder "$te" --rs_ada_ram_mib "${RAM_MIB:-32000}" --blocks_to_swap 18
          --moss_boost --moss_deterministic --block_swap_h2d_only --block_swap_ring_size 2
          --use_pinned_memory_for_block_swap)
fi
export RS_FUSION_STAGE=1
exec python "${launch[@]}" "${host[@]}" --devices "${DEVICES:-0,1}" --output "$out" -- \
    "${opts[@]}" --pretrained_model_name_or_path "$model" --vae "$vae" \
    --dataset_config "$dataset" --output_name adapter --save_model_as safetensors \
    --mixed_precision bf16 --save_precision bf16 --network_train_unet_only \
    --learning_rate 0.0001 --optimizer_type AdamW --lr_scheduler constant \
    --gradient_checkpointing --cache_latents_to_disk --cache_text_encoder_outputs_to_disk \
    --vae_batch_size 1 --gradient_accumulation_steps 1 --max_data_loader_n_workers 0 \
    --seed 42 --skip_until_initial_step --attn_mode torch --max_train_steps "$7"
