"""Check local nuScenes indices before fitting the trajectory planner."""
from pathlib import Path
import pickle

import numpy as np


def validate_indices(parts, official, sft_scenes=()):
    owners = {}
    for split, records in parts.items():
        if not records and split != "test":
            raise ValueError(f"Missing records for {split}")
        for rec in records:
            name, scene, token = rec["scene_name"], rec["scene_token"], rec["sample_token"]
            if name not in official[split] or not scene or not token:
                raise ValueError(f"Incorrect nuScenes split: {split} {name} {token}")
            if split != "train" and scene in sft_scenes:
                raise ValueError(f"SFT training scene found in planner {split}: {scene}")
            path = Path(rec["vision_path"].replace("\\", "/"))
            if path.name != f"{token}.pt":
                raise ValueError(f"Feature/token mismatch: {path}")
            if ("frame", token) in owners:
                raise ValueError(f"Duplicate frame: {token}")
            owners["frame", token] = split
            if owners.setdefault(("scene", scene), split) != split:
                raise ValueError(f"Shared scene: {scene}")


def official_splits():
    from nuscenes.utils import splits
    return {name: set(getattr(splits, name)) for name in ("train", "val", "test")}


def check_training_index(index_path, train, kb):
    # Only load trusted local build_index_v2 outputs, never downloaded pickle files.
    folder = Path(index_path).parent
    parts = {"train": train}
    for name in ("val", "test"):
        path = folder / f"{name}.pkl"
        if path.is_file():
            with path.open("rb") as f:
                parts[name] = pickle.load(f)
    validate_indices(parts, official_splits())
    for rec in train:
        values = np.asarray(rec[f"decisions_{kb}"])
        if (values.shape != (3,) or values.dtype.kind not in "iu"
                or (values < 0).any() or (values >= 9).any()):
            raise ValueError(f"Invalid {kb} decisions for {rec['sample_token']}")
