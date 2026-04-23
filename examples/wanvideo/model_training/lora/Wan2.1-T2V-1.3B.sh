#!/bin/bash

# ============================================================
# GPU Environment (auto-detect MUSA/CUDA)
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../setup_env.sh" 8

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_NAME="/path/to/datasets/Tom-and-Jerry-VideoGeneration-Dataset/videos"
DATASET_META_NAME="/path/to/datasets/Tom-and-Jerry-VideoGeneration-Dataset/metadata.csv"

echo "=============================================="
echo "Dataset Configuration"
echo "=============================================="
echo "  - Base path: $DATASET_NAME"
echo "  - Metadata: $DATASET_META_NAME"
echo "=============================================="

source DiffSynth-Studio-musa-patch/.venv/bin/activate

python -m accelerate.commands.accelerate_cli launch \
  --config_file "$ACCELERATE_CONFIG" \
  --num_processes 8 \
  --mixed_precision="bf16" \
  DiffSynth-Studio-musa-patch/examples/wanvideo/model_training/train.py \
  --dataset_base_path "$DATASET_NAME" \
  --dataset_metadata_path "$DATASET_META_NAME" \
  --height 352 \
  --width 528 \
  --num_frames 81 \
  --dataset_repeat 1 \
  --gradient_accumulation_steps 4 \
  --model_id_with_origin_paths "/path/to/models/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors,/path/to/models/Wan2.1-T2V-1.3B:models_t5_umt5-xxl-enc-bf16.pth,/path/to/models/Wan2.1-T2V-1.3B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 4 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-T2V-1.3B-lora" \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 32 \
  --save_steps 20 \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --recompute_num_layers 40 \
  "$@"
