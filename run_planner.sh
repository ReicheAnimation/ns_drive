#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/e2e_planning/Diffusion-Planner-main"
python -m torch.distributed.run --standalone --nproc-per-node="${GPUS:-8}" \
  -m nuscenes_ext.train_nusc_ablation \
  --variant "${VARIANT:-v3}" --kb "${KB:-best}" \
  --index_dir "${INDEX_DIR:-nuscenes_ext/index_v2}" \
  --vision_root "${VISION_ROOT:-}" \
  --save_dir "${SAVE_DIR:-training_log/scene_v2}" \
  --train_epochs 380 --save_utd 5 "$@"
