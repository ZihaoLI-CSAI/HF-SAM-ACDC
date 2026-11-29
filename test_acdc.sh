#!/usr/bin/env bash
# Test the 300-epoch ACDC checkpoint. Metrics are computed after resizing
# predictions back to the stored 256 resolution, in voxels.
set -euo pipefail
cd "$(dirname "$0")"

VOLUME_PATH="${VOLUME_PATH:-./data/ACDC/test_vol_h5}"
CKPT="${CKPT:-./checkpoints/sam_vit_b_01ec64.pth}"
LORA_CKPT="${LORA_CKPT:-./output/ACDC_512_pretrain_vit_b_epo300_bs8_lr0.005_s2345/epoch_299.pth}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/test_acdc}"

python test.py \
  --dataset ACDC \
  --volume_path "${VOLUME_PATH}" \
  --list_dir ./lists/lists_ACDC \
  --output_dir "${OUTPUT_DIR}" \
  --num_classes 3 \
  --img_size 512 \
  --input_size 512 \
  --rank 5 \
  --vit_name vit_b \
  --module sam_lora_image_encoder \
  --ckpt "${CKPT}" \
  --lora_ckpt "${LORA_CKPT}" \
  --is_savenii
