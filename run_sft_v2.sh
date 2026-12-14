#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${IMAGE_ROOT:?Set IMAGE_ROOT to the nuScenes root}"
export TOKENIZERS_PARALLELISM=false
python -m torch.distributed.run --standalone --nproc-per-node="${GPUS:-4}" \
  -m proposition_model.train \
  --qwen_model "${QWEN_MODEL:-Qwen/Qwen3.5-4B}" --image_root "$IMAGE_ROOT" \
  --output_dir "${OUTPUT_DIR:-outputs/sft_v2_scene}" \
  --train_data proposition_model/train_data.json \
  --drivelmm_train_data drivelmmo1/DriveLMMo1_TRAIN.json \
  --kb_dir driving_knowledge_pipeline/knowledge_bases \
  --prop_vocab proposition_model/prop_vocab.json \
  --split_seed 42 --split_ratio 7:1:2 --mix_with_drivelmm true \
  --per_view_width 384 --per_view_height 216 --top_k_per_template 64 \
  --prompt_concept_examples_k 64 --concept_loss_weight 3.0 \
  --freeze_qwen_vision false --freeze_qwen_lm false --use_lora false \
  --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 2 --learning_rate 1e-5 --num_train_epochs 10 \
  --bf16 true --warmup_ratio 0.05 --max_grad_norm 1.0 \
  --eval_strategy epoch --save_strategy epoch --report_to none "$@"
