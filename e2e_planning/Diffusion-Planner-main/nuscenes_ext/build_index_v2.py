"""v2 preprocessing.

Reads the v1 pkls that `build_index.py` already produced and enriches each record
with two additional fields:
    * ``decisions_best``  : np.ndarray shape (3,) int64  — decision indices from the
                            `nuscenes_full_top16_best_utilities.json` knowledge base
    * ``decisions_zero``  : np.ndarray shape (3,) int64  — from the `_zero_` KB

Ordering of the 3 slots is fixed by ``TEMPLATE_ORDER`` below; ordering of the 9
possible decision values is fixed by ``DECISION_VOCAB``. Any decision string not in
``DECISION_VOCAB`` raises — you asked for zero-tolerance on missing labels.

Usage::
    python -m nuscenes_ext.build_index_v2 \
        --v1_index_dir nuscenes_ext/index \
        --best_json /path/to/nuscenes_full_top16_best_utilities.json \
        --zero_json /path/to/nuscenes_full_top16_zero_utilities.json \
        --out_dir nuscenes_ext/index_v2
"""
import argparse
import json
import os
import pickle
from typing import Dict, List

import numpy as np
from tqdm import tqdm

# The 3 slots the model receives per sample. Order matters — v2 will treat these
# as three distinct Embedding tables and index by position.
TEMPLATE_ORDER = ("avoid_collision", "least_likely_incident", "safest_action")

# Union of decision values seen across both KBs (vocab size = 9).
# ``best`` KB uses 7 of them; ``zero`` KB uses all 9. Fixed ordering here.
DECISION_VOCAB = (
    "choose_slow_down_assess",
    "choose_maintain_speed",
    "choose_stop",
    "choose_none",
    "no_match",
    "choose_brake",
    "choose_change_lane_right",
    "choose_change_lane_left",
    "choose_speed_up",
)
DECISION_TO_IDX = {v: i for i, v in enumerate(DECISION_VOCAB)}
VOCAB_SIZE = len(DECISION_VOCAB)


def _load_kb(path: str) -> Dict[str, np.ndarray]:
    """Return ``sample_token -> (3,) int64 decision indices``.

    Records without every template raise. Values outside DECISION_VOCAB raise.
    """
    with open(path) as f:
        d = json.load(f)
    if tuple(d["templates"]) != TEMPLATE_ORDER:
        raise ValueError(f"Incorrect template order in {path}, expected {TEMPLATE_ORDER!r}")
    out: Dict[str, np.ndarray] = {}
    for rec in tqdm(d["records"], desc=f"index {os.path.basename(path)}"):
        tok = rec["sample_token"]
        if tok in out:
            raise ValueError(f"Duplicate KB sample {tok} in {path}")
        dec = rec["decisions"]
        idxs = np.array(
            [DECISION_TO_IDX[dec[t]] for t in TEMPLATE_ORDER],
            dtype=np.int64,
        )
        out[tok] = idxs
    return out


def _enrich_split(records: List[dict], best_map: Dict[str, np.ndarray],
                  zero_map: Dict[str, np.ndarray]) -> List[dict]:
    for r in tqdm(records, desc="enrich"):
        tok = r["sample_token"]
        # Zero-tolerance: KeyError if the KB is stale relative to the pkl.
        r["decisions_best"] = best_map[tok]
        r["decisions_zero"] = zero_map[tok]
    return records


def _dump(records: List[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1_index_dir", required=True,
                        help="Directory containing train.pkl/val.pkl/test.pkl from build_index.py")
    parser.add_argument("--sft_train_data", help="Optional resolved SFT training JSON for a cross-stage scene check")
    parser.add_argument("--best_json", required=True)
    parser.add_argument("--zero_json", required=True)
    parser.add_argument("--out_dir", required=True)
    args = parser.parse_args()

    print(f"Reading KBs …")
    best_map = _load_kb(args.best_json)
    zero_map = _load_kb(args.zero_json)
    print(f"  best: {len(best_map)} entries, zero: {len(zero_map)} entries")

    # sanity check: overlap
    common = set(best_map) & set(zero_map)
    print(f"  common tokens across KBs: {len(common)}")

    # distribution check — helpful to spot upstream drift
    for name, kb in (("best", best_map), ("zero", zero_map)):
        c = np.zeros((3, VOCAB_SIZE), dtype=np.int64)
        for arr in kb.values():
            for slot, v in enumerate(arr):
                c[slot, v] += 1
        print(f"  --- {name} counts per template ---")
        for slot, tpl in enumerate(TEMPLATE_ORDER):
            top = np.argsort(-c[slot])[:3]
            desc = ", ".join(f"{DECISION_VOCAB[i]}={c[slot,i]}" for i in top)
            print(f"    {tpl:22s} top3: {desc}")

    from pathlib import Path
    from nuscenes_ext.split_guard import official_splits, validate_indices
    from nuscenes_ext.build_index import compute_normalization

    src, dst = Path(args.v1_index_dir), Path(args.out_dir)
    if src.resolve() == dst.resolve():
        raise ValueError("Use separate v1 and v2 index directories")
    parts = {}
    for split in ("train", "val", "test"):
        path = src / f"{split}.pkl"
        if split == "test" and not path.exists():
            if (dst / "test.pkl").exists():
                raise ValueError("Stale test.pkl in destination. Choose a fresh directory.")
            continue
        with path.open("rb") as f:
            parts[split] = pickle.load(f)
    sft_scenes = set()
    if args.sft_train_data:
        training = json.loads(Path(args.sft_train_data).read_bytes())
        if training.get("split_name") != "train" or not training["samples"]:
            raise ValueError("Expected the resolved SFT train split")
        sft_scenes = {r["sample_id"].split("_")[0] for r in training["samples"]}
    validate_indices(parts, official_splits(), sft_scenes)
    for records in parts.values():
        _enrich_split(records, best_map, zero_map)
    norm = compute_normalization(parts["train"])
    for split, records in parts.items():
        _dump(records, str(dst / f"{split}.pkl"))
        print(f"{split}: {len(records)} frames, {len({r['scene_token'] for r in records})} scenes")
    (dst / "normalization.json").write_text(json.dumps(norm, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
