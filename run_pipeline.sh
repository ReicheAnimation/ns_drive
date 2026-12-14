#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$PWD
OUT=$ROOT/outputs
FEATURES=$OUT/cache/features
BASE=$ROOT/e2e_planning/Diffusion-Planner-main
stage=${1:-help}
if [[ "$stage" == annotate || "$stage" == all ]]; then
  : "${OPENAI_API_KEY:?Inject a provider key via the environment}"
  : "${OPENAI_BASE_URL:?Set the provider endpoint in the environment}"
  : "${ANNOTATION_MODEL:?Set the annotation model name}"
else
  unset OPENAI_API_KEY OPENAI_BASE_URL
fi
case "$stage" in
  all|sft|cache|index)
    : "${IMAGE_ROOT:?Set IMAGE_ROOT to the nuScenes root}"
    export IMAGE_ROOT="$(cd "$IMAGE_ROOT" && pwd)"
    [[ -d "$IMAGE_ROOT/samples" ]] || { echo "Missing nuScenes samples" >&2; exit 1; }
    ;;
esac

run_stage() {
  case "$1" in
    annotate)
      python -m driving_knowledge_pipeline.prepare
      python -m driving_knowledge_pipeline.skill_harness_pipeline --model "$ANNOTATION_MODEL"
      unset OPENAI_API_KEY OPENAI_BASE_URL
      ;;
    data)
      python -m proposition_model.data_builder
      python -m proposition_model.scene_data
      ;;
    sft)
      GPUS=${SFT_GPUS:-4} OUTPUT_DIR="$OUT/sft_v2_scene" bash run_sft_v2.sh
      ;;
    cache)
      for task in cases planner; do
        python -m torch.distributed.run --standalone --nproc-per-node="${CACHE_GPUS:-1}" \
          -m vision_cache.export "$task" --root "$IMAGE_ROOT" --checkpoint "$OUT/sft_v2_scene"
      done
      ;;
    symbolic)
      python -m symbolic_learning.train
      ;;
    index)
      train=$(python -c 'from pathlib import Path; import json; print(Path(json.loads(Path("outputs/splits.json").read_bytes())["train"]).resolve(strict=True))')
      (
        cd "$BASE"
        python -m nuscenes_ext.build_index --nusc_root "$IMAGE_ROOT" --vision_root "$FEATURES" \
          --trainval_only --out_dir "$OUT/index"
        python -m nuscenes_ext.build_index_v2 --v1_index_dir "$OUT/index" \
          --best_json "$OUT/symbolic/best.json" --zero_json "$OUT/symbolic/zero.json" \
          --sft_train_data "$train" --out_dir "$OUT/index_v2"
      )
      ;;
    planner)
      GPUS=${PLANNER_GPUS:-8} INDEX_DIR="$OUT/index_v2" VISION_ROOT="$FEATURES" \
        SAVE_DIR="${SAVE_DIR:-$OUT/planner}" bash run_planner.sh
      ;;
    *)
      echo 'Usage: bash run_pipeline.sh {all|annotate|data|sft|cache|symbolic|index|planner}'
      [[ "$1" == help ]]
      ;;
  esac
}
if [[ "$stage" == all ]]; then
  for step in annotate data sft cache symbolic index planner; do
    run_stage "$step"
  done
else
  run_stage "$stage"
fi
