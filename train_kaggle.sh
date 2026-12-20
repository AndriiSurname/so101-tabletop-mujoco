#!/usr/bin/env bash
set -e

DATASET_REPO="${DATASET_REPO:-<your-hf-username/dataset-name>}"
POLICY_REPO="${POLICY_REPO:-<your-hf-username/model-name>}"

accelerate launch \
  --multi_gpu \
  --num_processes=2 \
  --mixed_precision=fp16 \
  $(which lerobot-train) \
  --policy.type=act \
  --dataset.repo_id="${DATASET_REPO}" \
  --output_dir=/kaggle/working/act_v3_50k \
  --job_name=act_v3_50k \
  --steps=50000 \
  --batch_size=16 \
  --save_freq=10000 \
  --policy.device=cuda \
  --policy.push_to_hub=true \
  --policy.repo_id="${POLICY_REPO}" \
  --trackio.enable=false
