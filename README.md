# FORGE training pipeline

Use Linux, Bash, Python 3.10+ and a compatible PyTorch / torchvision pair with BF16 support for training. Run from a fresh extraction. Install the dependencies with `python -m pip install -r requirements.txt`. The archive contains source code, a seed catalog and synthetic checks. Supply datasets and model weights separately.

## Inputs

- Place DriveLMM-o1 training records at `drivelmmo1/DriveLMMo1_TRAIN.json`. Each object needs idx (sceneToken_sampleToken_questionNumber), image (six camera paths relative to the nuScenes root), question and answer. Use records from official nuScenes training scenes.
- Set IMAGE_ROOT to the nuScenes root containing samples/, maps/ and v1.0-trainval/. The CAN bus expansion under can_bus/ is optional. Keep the root mounted at the same path during training.
- QWEN_MODEL defaults to Qwen/Qwen3.5-4B. To work offline, point it to a local checkpoint with its processor. Keep this base model available when exporting features.
- Annotation sends prompts containing dataset text to the configured OpenAI-compatible Chat Completions provider and may incur charges. Inject OPENAI_API_KEY, OPENAI_BASE_URL and ANNOTATION_MODEL through your job environment. Keep credentials out of files and command arguments. Only annotate and all need provider access.

## Run

```bash
export IMAGE_ROOT=/data/nuscenes
export QWEN_MODEL=/models/Qwen3.5-4B
export SFT_GPUS=4 CACHE_GPUS=1 PLANNER_GPUS=8
bash run_pipeline.sh all
```

Alternatively run each stage in order with `bash run_pipeline.sh STAGE`. If you already have matching annotations, the prepared action JSON with partition labels, the runtime catalog and three rule files, start at data. Use a clean project directory for a changed dataset, split, checkpoint or shard count.

| Stage | Processing and outputs |
|---|---|
| annotate | Split action QA by whole scenes (7:1:2 targets, seed 42). Write drivelmmo1/DriveLMMo1_TRAIN_action_only.json. Run driving_knowledge_pipeline with proposition_catalog_v1.json. Expand the catalog on training data only. Write proposition_catalog_runtime.json and knowledge_bases/{avoid_collision,least_likely_incident,safest_action}_rules.json under driving_knowledge_pipeline. |
| data | Build the scene vocabulary and labeled records. Validate scene, frame and individual camera disjointness. Auxiliary QA requires the training frame and all six matching cameras. outputs/splits.json points to the three partitions. The adjacent train_kb/ contains rules with training support only. |
| sft | run_sft_v2.sh trains both towers with six 384 x 216 tiles. V2 registers `<concept_bos>`, `<concept_eos>` and numbered `<concept_i>` special tokens, resizes embeddings and weights concept loss by 3. Each template selects up to 64 scene propositions. The checkpoint and concept_token_map.json go to outputs/sft_v2_scene/. |
| cache | vision_cache.export restores the V2 token map and weights. cases decodes the labeled partitions. planner decodes three templates per nuScenes trainval frame using six cameras and speed from current and preceding poses. Save sharded predictions in outputs/cache/{cases,planner}/ and pre-merger BF16 patches from the penultimate visual block in outputs/cache/features/v1.0-trainval/SAMPLE_TOKEN.pt. The planner expects 1024 channels. |
| symbolic | symbolic_learning.train fits ACT-R utilities for 20 epochs with top-16 scene gates from training rules. Select by validation micro-F1 and evaluate on test. outputs/symbolic/best.json uses learned utilities and argmax. zero.json samples with zero utilities. |
| index | Build outputs/index/ and outputs/index_v2/ using official nuScenes train/val scenes. Fit normalization on train and check SFT training scenes against planner held-out scenes. Only load trusted locally generated pickle files. |
| planner | Train the diffusion planner with KB=best, VARIANT=v3 for 380 epochs. The variant names the planner architecture. SFT always uses V2. Set KB=zero and a separate absolute SAVE_DIR for the baseline. Default output is outputs/planner/. |

For a single-device cache export, the two commands below replace the cache stage. Each requires a fresh shard destination. Keep all shards from one run together.

```bash
python -m vision_cache.export cases --root "$IMAGE_ROOT"
python -m vision_cache.export planner --root "$IMAGE_ROOT"
```

The planner retains the original command channel derived from the future trajectory. The internal DriveLMM split is independent of the official nuScenes planner split. Regenerate all downstream artifacts after changing the split. This public pipeline uses the supervised checkpoint directly. Its results may differ from the paper.

## Offline checks

```bash
python -m unittest test_scene_data
python smoke_public_training.py
python smoke_pipeline.py
```

The last check uses synthetic images, simulated annotations, a tiny backbone and stand-in nuScenes records. It exercises V2 optimization, checkpoint reload, patch export, symbolic fitting, decision join and a CPU planner update. Full dataset indexing, provider access, pretrained weights and distributed execution require separate validation.

## Acknowledgments

We thank Yinan Zheng and colleagues for releasing Diffusion Planner (ICLR 2025). FORGE's trajectory planner adapts their conditional diffusion formulation and implementation to condition trajectory denoising on symbolic decisions. [Paper](https://arxiv.org/abs/2501.15564) | [Official implementation](https://github.com/ZhengYinan-AIR/Diffusion-Planner)

The planning evaluation code references UniAD. Retain upstream attribution and applicable license terms.
