"""Export SFT-V2 predictions and pre-merger vision patches for the planner."""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from tqdm import tqdm

from proposition_model.data_builder import TEMPLATE_NAMES
from proposition_model.dataset_v2 import PropositionDatasetV2, PANORAMA_LAYOUT
from proposition_model.model import _extract_visual_module
from proposition_model.scene_data import load_train_samples, PARTS, validate_splits, write_json
from proposition_model.test import _setup_model_and_tokenizer


def load_v2(checkpoint, image_root, device):
    manifest = json.loads((checkpoint / "concept_token_map.json").read_bytes())
    names = {int(k): v for k, v in manifest["local_prop_id_to_name"].items()}
    model, processor, bos, eos, tokens, _ = _setup_model_and_tokenizer(
        SimpleNamespace(checkpoint=str(checkpoint), device=device), len(names), names)
    expected = {int(k): v for k, v in manifest["concept_token_ids"].items()}
    if (bos, eos, tokens) != (manifest["concept_bos_token_id"], manifest["concept_eos_token_id"], expected):
        raise ValueError("V2 tokenizer does not match the saved special-token mapping")
    model.eval().requires_grad_(False)
    width, height = manifest["tile"]
    dataset = PropositionDatasetV2(
        data_file="", data_records=[], image_root=image_root, processor=processor,
        num_props=len(names), selected_global_prop_ids=manifest["selected_global_prop_ids"],
        template_selected_global_prop_ids=manifest["template_selected_global_prop_ids"],
        local_prop_id_to_name=names, concept_token_ids=tokens,
        concept_bos_token_id=bos, concept_eos_token_id=eos,
        composite_view_width=width, composite_view_height=height,
        prompt_concept_examples_k=manifest["prompt_concept_examples_k"])
    return model, dataset, names


@torch.inference_mode()
def save_patches(visual, item, target, layer=-2):
    """Capture the requested transformer block before spatial merging."""
    captured = []

    def hook(module, args, output):
        x = output[0] if isinstance(output, (list, tuple)) else output
        captured.append(x.detach().clone())

    handle = visual.blocks[layer].register_forward_hook(hook)
    grid = item["image_grid_thw"]
    try:
        param = next(visual.parameters())
        visual(hidden_states=item["pixel_values"].to(param), grid_thw=grid.to(param.device))
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError("Vision block was not executed exactly once")
    patches = captured[0]
    if patches.ndim == 3 and patches.size(0) == 1:
        patches = patches[0]
    if patches.ndim != 2 or patches.size(0) != int(grid.prod()):
        raise ValueError(f"Unexpected pre-merger patch dimensions {patches.shape} for {grid}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    torch.save(dict(vision_features=patches.to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    image_grid_thw=grid.cpu(), layer_index=layer), tmp)
    tmp.replace(target)
    return tuple(patches.shape)


@torch.inference_mode()
def predict(model, dataset, names, row, reasoning, feature=None):
    # No answer, rule ID, target proposition or reasoning field enters the prompt.
    dataset.samples = [{k: row[k] for k in ("sample_id", "question_template",
                       "question_template_id", "images", "ego_speed")}]
    item = dataset[0]
    if int(item["prompt_length"]) != len(item["input_ids"]):
        raise ValueError("Inference prompts must not contain targets")
    if feature is not None:
        visual = _extract_visual_module(model.qwen_vlm)
        shape = save_patches(visual, item, feature)
        if shape[1] != 1024:
            raise ValueError(f"Default planner requires 1024 visual channels, received {shape[1]}")
    _, ids = model.generate_reasoning_and_concepts(
        pixel_values=item["pixel_values"], image_grid_thw=item["image_grid_thw"],
        input_ids=item["input_ids"][None], attention_mask=item["attention_mask"][None],
        mm_token_type_ids=item["mm_token_type_ids"][None],
        reasoning_max_new_tokens=reasoning, concept_max_new_tokens=24)
    return sorted({names[i] for i in ids[0]})


def cases():
    paths = json.loads(Path("outputs/splits.json").read_bytes())
    parts = {k: load_train_samples(paths[k]) for k in PARTS}
    validate_splits(parts)
    for part, rows in parts.items():
        for row in rows:
            yield part, row


def planner_frames(root, version):
    from nuscenes.nuscenes import NuScenes
    import math
    api = NuScenes(version=version, dataroot=str(root), verbose=False)
    for sample in api.sample:
        images = []
        for channel in (c for line in PANORAMA_LAYOUT for c in line):
            data = api.get("sample_data", sample["data"][channel])
            images.append(data["filename"])
        # Use only current and previous poses, never the target trajectory.
        lidar = api.get("sample_data", sample["data"]["LIDAR_TOP"])
        speed = 0.0
        if lidar["prev"]:
            prev = api.get("sample_data", lidar["prev"])
            dt = (lidar["timestamp"] - prev["timestamp"]) / 1e6
            if dt > 0:
                poses = [api.get("ego_pose", x["ego_pose_token"])["translation"][:2]
                         for x in (lidar, prev)]
                speed = 3.6 * math.dist(*poses) / dt
        yield dict(sample_token=sample["token"], scene_token=sample["scene_token"],
                   version=version, images=images, ego_speed=speed)


def export(args, rank, world, predict_one):
    folder = args.output / args.mode
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{rank:04d}-of-{world:04d}.jsonl"
    if dest.exists():
        raise FileExistsError(f"Choose a fresh output directory or remove the old shard: {dest}")
    with dest.with_suffix(".tmp").open("w", encoding="utf8") as f:
        if args.mode == "cases":
            for i, (part, row) in enumerate(tqdm(cases(), disable=rank != 0)):
                if i % world != rank:
                    continue
                f.write(json.dumps(dict(sample_id=row["sample_id"], split=part,
                    predicted_concepts=predict_one(row, None))) + "\n")
        else:
            for i, frame in enumerate(tqdm(planner_frames(args.root, args.version), disable=rank != 0)):
                if i % world != rank:
                    continue
                scene, token = frame["scene_token"], frame["sample_token"]
                feature = args.output / "features" / args.version / f"{token}.pt"
                predictions = {}
                for slot, template in enumerate(TEMPLATE_NAMES):
                    row = dict(frame, sample_id=f"{scene}_{token}_{slot+2}",
                               question_template=template, question_template_id=slot)
                    predictions[template] = predict_one(row, feature if slot == 0 else None)
                f.write(json.dumps(dict(scene_token=scene, sample_token=token,
                    version=args.version, predictions=predictions)) + "\n")
    dest.with_suffix(".tmp").replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("cases", "planner"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("outputs/sft_v2_scene"))
    parser.add_argument("--output", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--version", default="v1.0-trainval", choices=["v1.0-trainval"])
    parser.add_argument("--reasoning-tokens", type=int, default=192)
    args = parser.parse_args()
    rank, world = int(os.getenv("RANK", "0")), int(os.getenv("WORLD_SIZE", "1"))
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda:" + os.getenv("LOCAL_RANK", "0")
        torch.cuda.set_device(device)
    model, dataset, names = load_v2(args.checkpoint, args.root, device)
    export(args, rank, world, lambda row, target: predict(
        model, dataset, names, row, args.reasoning_tokens, target))


if __name__ == "__main__":
    main()
