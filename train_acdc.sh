#!/usr/bin/env bash
# HF-SAM on ACDC, following the paper: ViT-B, LoRA rank 5, 300 epochs, AdamW.
# ACDC slices are stored at 256 and resized to 512 by the loader.
# Paper hardware is 2 x GTX 3090 with batch size 8 on each GPU.
set -euo pipefail
cd "$(dirname "$0")"

ROOT_PATH="${ROOT_PATH:-./data/ACDC/train_npz}"
CKPT="${CKPT:-./checkpoints/sam_vit_b_01ec64.pth}"
OUTPUT="${OUTPUT:-./output}"
N_GPU="${N_GPU:-2}"
BATCH_SIZE="${BATCH_SIZE:-8}"

python train.py \
  --dataset ACDC \
  --root_path "${ROOT_PATH}" \
  --output "${OUTPUT}" \
  --list_dir ./lists/lists_ACDC \
  --num_classes 3 \
  --img_size 512 \
  --batch_size "${BATCH_SIZE}" \
  --n_gpu "${N_GPU}" \
  --max_epochs 300 \
  --stop_epoch 300 \
  --rank 5 \
  --base_lr 0.005 \
  --dice_param 0.9 \
  --warmup \
  --AdamW \
  --geom_aug 1 \
  --ckpt "${CKPT}" \
  --vit_name vit_b \
  --module sam_lora_image_encoder \
  --seed 2345
