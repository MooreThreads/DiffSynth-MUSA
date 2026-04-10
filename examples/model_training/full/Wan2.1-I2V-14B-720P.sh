export MUSA_VISIBLE_DEVICES=4,5,6,7
source DiffSynth-Studio-musa-patch/.venv/bin/activate
python -m accelerate.commands.accelerate_cli launch --config_file <WORKSPACE>/DiffSynth-Studio/DiffSynth-Studio-musa-patch/examples/model_training/full/accelerate_config_fsdp2_mtwan.yaml \
  --num_processes 4 --use_fsdp DiffSynth-Studio-musa-patch/examples/model_training/train.py\
  --dataset_base_path <WORKSPACE>/DiffSynth-Studio/data/demo_video_dataset/videos \
  --dataset_metadata_path <WORKSPACE>/DiffSynth-Studio/data/demo_video_dataset/metatdata.csv \
  --height 256 \
  --width 512 \
  --num_frames 1 \
  --batch_size 1 \
  --dataset_repeat 100 \
  --gradient_accumulation_steps 4 \
  --model_id_with_origin_paths "/path/to/models/Wan2.1-I2V-14B-720P:diffusion_pytorch_model*.safetensors,/path/to/models/Wan2.1-I2V-14B-720P:models_t5_umt5-xxl-enc-bf16.pth,/path/to/models/Wan2.1-I2V-14B-720P:Wan2.1_VAE.pth,/path/to/models/Wan2.1-I2V-14B-720P:models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-I2V-14B-720P_full" \
  --trainable_models "dit" \
  --extra_inputs "input_image" \
  --use_gradient_checkpointing_offload \
  --initialize_model_on_cpu