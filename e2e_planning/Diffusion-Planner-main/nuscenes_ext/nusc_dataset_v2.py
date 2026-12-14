"""v2 Dataset — adds a 3-slot decision vector controlled by ``--kb``."""
import json
import os
import pickle
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset


class NuscDiffusionDatasetV2(Dataset):
    """Same as v1 dataset, plus a single (3,) int64 ``decisions`` tensor picked
    from the KB selected at construction time.
    """
    def __init__(
        self,
        index_pkl: str,
        normalization_json: str,
        kb: str = "best",
        split: str = "train",
        vision_root: Optional[str] = None,
    ):
        assert kb in ("best", "zero"), f"unknown --kb {kb!r}"
        self.kb = kb
        with open(index_pkl, "rb") as f:
            self.records = pickle.load(f)
        if split == "train":
            from nuscenes_ext.split_guard import check_training_index
            check_training_index(index_pkl, self.records, kb)
        with open(normalization_json, "r") as f:
            norm = json.load(f)
        self.fut_mean = torch.tensor(norm["fut"]["mean"], dtype=torch.float32)
        self.fut_std = torch.tensor(norm["fut"]["std"], dtype=torch.float32)
        self.hist_mean = torch.tensor(norm["hist"]["mean"], dtype=torch.float32)
        self.hist_std = torch.tensor(norm["hist"]["std"], dtype=torch.float32)
        self.lcf_mean = torch.tensor(norm["ego_lcf_feat"]["mean"], dtype=torch.float32)
        self.lcf_std = torch.tensor(norm["ego_lcf_feat"]["std"], dtype=torch.float32)
        self.split = split
        self.vision_root = os.path.abspath(vision_root) if vision_root else None
        if self.vision_root and os.path.isdir(os.path.join(self.vision_root, "features")):
            # Accept either .../output_trainval_win_4070 or its .../features child.
            self.vision_root = os.path.join(self.vision_root, "features")
        # sanity check the KB exists on record 0
        _ = self.records[0][f"decisions_{kb}"]

        if self.vision_root:
            first_path = self._resolve_vision_path(self.records[0])
            if not os.path.isfile(first_path):
                raise FileNotFoundError(
                    f"Cannot remap cached vision features under {self.vision_root!r}; "
                    f"first expected file is {first_path!r}"
                )

    def __len__(self) -> int:
        return len(self.records)

    def _load_vision(self, path: str) -> torch.Tensor:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        v = blob["vision_features"]
        if v.dtype != torch.float32:
            v = v.to(torch.float32)
        return v

    def _resolve_vision_path(self, rec: dict) -> str:
        if self.vision_root is None:
            return rec["vision_path"]

        # The PKLs may have been built on Linux. Preserve the version directory
        # (v1.0-trainval / v1.0-test) and replace only the feature-cache root.
        old_path = rec["vision_path"].replace("\\", "/")
        version = old_path.rstrip("/").split("/")[-2]
        filename = f'{rec["sample_token"]}.pt'
        return os.path.join(self.vision_root, version, filename)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        rec = self.records[idx]
        vision = self._load_vision(self._resolve_vision_path(rec))

        fut_offsets = torch.from_numpy(np.asarray(rec["ego_fut"], dtype=np.float32))
        fut_abs = torch.cumsum(fut_offsets, dim=0)
        fut_mask = torch.from_numpy(np.asarray(rec["ego_fut_mask"], dtype=np.float32))

        hist = torch.from_numpy(np.asarray(rec["ego_hist"], dtype=np.float32))
        lcf = torch.from_numpy(np.asarray(rec["ego_lcf_feat"], dtype=np.float32))
        cmd = torch.tensor(int(rec["cmd"]), dtype=torch.long)
        decisions = torch.from_numpy(np.asarray(rec[f"decisions_{self.kb}"], dtype=np.int64))

        return {
            "vision": vision,
            "ego_hist": (hist - self.hist_mean) / self.hist_std,
            "ego_lcf": (lcf - self.lcf_mean) / self.lcf_std,
            "cmd": cmd,
            "decisions": decisions,                 # (3,) int64
            "fut_abs_norm": (fut_abs - self.fut_mean) / self.fut_std,
            "fut_abs": fut_abs,
            "fut_mask": fut_mask,
            "sample_token": rec["sample_token"],
            "record_index": idx,
        }


def collate_fn_v2(batch):
    tokens = [b.pop("sample_token") for b in batch]
    idxs = [b.pop("record_index") for b in batch]
    out = {}
    for k in batch[0]:
        out[k] = torch.stack([b[k] for b in batch], dim=0)
    out["sample_token"] = tokens
    out["record_index"] = idxs
    return out
