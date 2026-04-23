#!/bin/bash

# ============================================================
# GPU Environment (auto-detect MUSA/CUDA)
# ============================================================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../setup_env.sh" 8

# ============================================================
# Dataset Configuration
# ============================================================
DATASET_NAME="/path/to/datasets/demo_video_dataset/videos"
DATASET_META_NAME="/path/to/datasets/demo_video_dataset/metadata.csv"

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
  --height 480 \
  --width 832 \
  --num_frames 49 \
  --dataset_repeat 100 \
  --gradient_accumulation_steps 4 \
  --model_id_with_origin_paths "/path/to/models/Wan2.2-I2V-A14B:high_noise_model/diffusion_pytorch_model*.safetensors,/path/to/models/Wan2.2-I2V-A14B:models_t5_umt5-xxl-enc-bf16.pth,/path/to/models/Wan2.2-I2V-A14B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.2-I2V-A14B-full" \
  --trainable_models "dit" \
  --save_steps 100 \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --recompute_num_layers 40 \
  --extra_inputs "input_image" \
  --use_gradient_checkpointing_offload \
  --max_timestep_boundary 1 \
  --min_timestep_boundary 0.358
  "$@"

python -m accelerate.commands.accelerate_cli launch \
  --config_file "$ACCELERATE_CONFIG" \
  --num_processes 8 \
  --mixed_precision="bf16" \
  DiffSynth-Studio-musa-patch/examples/wanvideo/model_training/train.py \
  --dataset_base_path "$DATASET_NAME" \
  --dataset_metadata_path "$DATASET_META_NAME" \
  --height 480 \
  --width 832 \
  --num_frames 49 \
  --dataset_repeat 100 \
  --gradient_accumulation_steps 4 \
  --model_id_with_origin_paths "/path/to/models/Wan2.2-I2V-A14B:low_noise_model/diffusion_pytorch_model*.safetensors,/path/to/models/Wan2.2-I2V-A14B:models_t5_umt5-xxl-enc-bf16.pth,/path/to/models/Wan2.2-I2V-A14B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.2-I2V-A14B-full" \
  --trainable_models "dit" \
  --save_steps 100 \
  --initialize_model_on_cpu \
  --batch_size 1 \
  --recompute_num_layers 40 \
  --extra_inputs "input_image" \
  --use_gradient_checkpointing_offload \
  --max_timestep_boundary 0.358 \
  --min_timestep_boundary 0
  "$@"
