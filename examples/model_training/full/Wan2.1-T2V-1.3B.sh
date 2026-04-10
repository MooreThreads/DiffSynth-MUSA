# export MUSA_VISIBLE_DEVICES=4,5,6,7
source DiffSynth-Studio-musa-patch/.venv/bin/activate
python -m accelerate.commands.accelerate_cli launch --config_file <WORKSPACE>/DiffSynth-Studio/DiffSynth-Studio-musa-patch/examples/model_training/full/accelerate_config_fsdp2.yaml \
  --num_processes 8 DiffSynth-Studio-musa-patch/examples/model_training/train.py \
  --dataset_base_path <WORKSPACE>/DiffSynth-Studio/data/demo_video_dataset/videos \
  --dataset_metadata_path <WORKSPACE>/DiffSynth-Studio/data/demo_video_dataset/metatdata.csv \
  --height 480 \
  --width 832 \
  --dataset_repeat 100 \
  --model_id_with_origin_paths "/path/to/models/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors,/path/to/models/Wan2.1-T2V-1.3B:models_t5_umt5-xxl-enc-bf16.pth,/path/to/models/Wan2.1-T2V-1.3B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/Wan2.1-T2V-1.3B_full" \
  --trainable_models "dit" \
  --tokenizer_path /path/to/models/Wan2.1-T2V-1.3B/google/umt5-xxl/ \
  --save_steps 100