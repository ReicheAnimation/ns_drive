"""DriveLMM scene splits and V2 QA joins. No model dependencies."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import random
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARTS = ("train", "val", "test")


def frame_key(sample_id):
    # DriveLMM IDs are <scene_token>_<sample_token>_<question_index>.
    fields = str(sample_id).strip().split("_")
    if len(fields) != 3 or not fields[0] or not fields[1] or not fields[2].isdigit():
        raise ValueError(f"Invalid DriveLMM sample_id: {sample_id!r}")
    return fields[0], fields[1]


def image_key(paths):
    if not isinstance(paths, list) or len(paths) != 6:
        raise ValueError("Expected six camera images")
    if any(not isinstance(p, str) or not p.strip() for p in paths):
        raise ValueError("Invalid camera image path")
    # Match absolute and relative nuScenes paths at the camera/filename boundary.
    return tuple("/".join(posixpath.normpath(p.replace("\\", "/")).split("/")[-2:])
                 for p in paths)


def validate_splits(parts):
    owners = {}
    seen = set()
    for name in PARTS:
        if not parts[name]:
            raise ValueError(f"Empty {name} split")
        for row in parts[name]:
            if row.get("partition") not in (None, name):
                raise ValueError("Cannot move annotated cases between splits")
            sid = row["sample_id"]
            scene, frame = frame_key(sid)
            if sid in seen:
                raise ValueError(f"Duplicate sample: {sid}")
            seen.add(sid)
            keys = [("scene", scene), ("frame", frame)]
            keys.extend(("image", path) for path in image_key(row["images"]))
            for key in keys:
                previous = owners.setdefault(key, name)
                if previous != name:
                    raise ValueError(f"{key} shared by {previous} and {name}. Rebuild the scene split.")


def split_scenes(rows, ratio, seed):
    if any(row.get("partition") is not None for row in rows):
        if any(row.get("partition") not in PARTS for row in rows):
            raise ValueError("Missing or invalid preassigned partition")
        if ratio != "7:1:2" or seed != 42:
            raise ValueError("Rebuild annotations before changing the preassigned split")
        parts = {name: [r for r in rows if r["partition"] == name] for name in PARTS}
        validate_splits(parts)
        return parts
    groups = defaultdict(list)
    for row in rows:
        groups[frame_key(row["sample_id"])[0]].append(row)
    if len(groups) < 3:
        raise ValueError("At least three distinct scenes are required")
    scenes = sorted(groups)
    random.Random(seed).shuffle(scenes)
    # Largest groups first; shuffling resolves ties independently of input order.
    scenes.sort(key=lambda key: -len(groups[key]))
    weights = parse_split_ratio(ratio)
    targets = {k: len(rows) * w / sum(weights) for k, w in zip(PARTS, weights)}
    parts = {k: [] for k in PARTS}
    for remaining, scene in zip(range(len(scenes), 0, -1), scenes):
        empty = [k for k in PARTS if not parts[k]]
        choices = empty if remaining == len(empty) else PARTS
        dest = max(choices, key=lambda k: targets[k] - len(parts[k]))
        parts[dest].extend(groups[scene])
    validate_splits(parts)
    return parts


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf8", delete=False) as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(f.name, path)


def resolve_split_paths(data_args):
    if data_args.val_data or data_args.test_data:
        if not (data_args.val_data and data_args.test_data):
            raise ValueError("Pass both val_data and test_data, or neither")
        paths = (data_args.train_data, data_args.val_data, data_args.test_data)
        parts = {}
        for name, path in zip(PARTS, paths):
            data = json.loads(Path(path).read_bytes())
            if data.get("split_name", name) != name:
                raise ValueError(f"Incorrect split_name for {path}")
            parts[name] = data["samples"]
        validate_splits(parts)
        return tuple(map(str, paths))

    source = Path(data_args.train_data)
    raw = source.read_bytes()
    data = json.loads(raw)
    parts = split_scenes(data["samples"], data_args.split_ratio, data_args.split_seed)
    # Separate old frame-level exports, label revisions and different seeds.
    tag = hashlib.sha256(raw).hexdigest()[:16]
    ratio = data_args.split_ratio.replace(":", "-")
    folder = (PROJECT_ROOT / data_args.split_output_dir /
              f"scene_v2_{ratio}_{data_args.split_seed}_{tag}")
    paths = []
    for name, samples in parts.items():
        path = folder / f"{source.stem}_{name}.json"
        payload = dict(data, samples=samples, num_samples=len(samples), split_name=name)
        if path.exists():
            if json.loads(path.read_bytes()) != payload:
                raise ValueError(f"Modified scene cache: {path}. Use a new split_output_dir.")
        else:
            write_json(path, payload)
        paths.append(str(path))
    return tuple(paths)


def train_rules(rules, train_ids):
    """Restrict canonical rules to supported training sources, including support counts."""
    result = []
    for rule in rules:
        sources = sorted(set(rule["source_samples"]).intersection(train_ids))
        if sources:
            result.append(dict(rule, source_samples=sources, support=len(sources)))
    return result


def parse_split_ratio(ratio: str) -> Tuple[int, int, int]:
    parts = ratio.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid split_ratio '{ratio}', expected format like 7:1:2")
    vals = tuple(int(p) for p in parts)
    if any(v <= 0 for v in vals):
        raise ValueError(f"Invalid split_ratio '{ratio}', each part must be > 0")
    return vals  # type: ignore[return-value]


_ACTION_TEMPLATE_PATTERNS: List[Tuple[str, str]] = [
    ("avoid_collision", "best way to avoid a collision"),
    ("least_likely_incident", "least likely to cause a traffic incident"),
    ("safest_action", "safest action for the ego vehicle"),
]


def infer_action_template_from_question(question: str) -> Optional[str]:
    q = str(question).strip().lower()
    for template, pattern in _ACTION_TEMPLATE_PATTERNS:
        if pattern in q:
            return template
    return None


def extract_step_by_step_reasoning(answer: str) -> str:
    text = str(answer or "").strip()
    if not text:
        return ""
    m = re.search(
        r"\*\*Step-by-Step Reasoning\*\*:\s*(.*?)(?:\n\s*\*\*Final Answer\*\*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m:
        cot = m.group(1).strip()
        if cot:
            return cot
    return text


def load_train_samples(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload.get("samples", [])
    if not isinstance(samples, list):
        raise ValueError(f"Invalid dataset format in {path}: missing samples list.")
    return samples


def build_mixed_train_records(
    drivelmm_train_data: str,
    kb_train_samples: List[Dict[str, Any]],
    include_non_action: bool = True,
) -> List[Dict[str, Any]]:
    with open(drivelmm_train_data, "r", encoding="utf-8") as f:
        raw_records = json.load(f)
    if not isinstance(raw_records, list):
        raise ValueError(f"Invalid DriveLMM data format in {drivelmm_train_data}: expected list.")

    kb_by_sample_id: Dict[str, Dict[str, Any]] = {}
    for s in kb_train_samples:
        sid = str(s.get("sample_id", "")).strip()
        if sid:
            kb_by_sample_id[sid] = s

    frames = {}
    for sid, sample in kb_by_sample_id.items():
        key = frame_key(sid)
        views = image_key(sample["images"])
        if frames.setdefault(key, views) != views:
            raise ValueError(f"Inconsistent frame images for {sid}")
    matched = set()
    mixed: List[Dict[str, Any]] = []
    kept_non_action = 0
    kept_action_covered = 0
    dropped_action_uncovered = 0

    for rec in raw_records:
        if not isinstance(rec, dict):
            continue
        sample_id = str(rec.get("idx", "")).strip()
        if not sample_id:
            continue
        images = rec.get("image", [])
        if not isinstance(images, list) or not images:
            continue
        question = str(rec.get("question", "")).strip()
        answer = str(rec.get("answer", "")).strip()
        if not question or not answer:
            continue

        # Match both the frame identity and every camera path. Never trust the
        # question type alone to decide whether a frame belongs in training.
        key = frame_key(sample_id)
        if key not in frames or image_key(images) != frames[key]:
            continue
        template = infer_action_template_from_question(question)
        if template is None:
            if include_non_action:
                mixed.append(
                    {
                        "sample_id": sample_id,
                        "images": images,
                        "question_template": "raw_dialogue",
                        "question_template_id": -1,
                        "target_prop_ids": [],
                        "custom_prompt_text": question,
                        "target_reasoning_text": answer,
                    }
                )
                kept_non_action += 1
            continue

        kb_item = kb_by_sample_id.get(sample_id)
        if kb_item is None:
            dropped_action_uncovered += 1
            continue

        if sample_id in matched:
            raise ValueError(f"Duplicate action annotation: {sample_id}")
        matched.add(sample_id)
        reasoning = extract_step_by_step_reasoning(answer)
        mixed.append(
            {
                "sample_id": sample_id,
                "images": images,
                "question_template": str(kb_item.get("question_template", template)),
                "question_template_id": int(kb_item.get("question_template_id", 0)),
                "target_prop_ids": list(kb_item.get("target_prop_ids", [])),
                "source_rule_ids": list(kb_item.get("source_rule_ids", [])),
                "ego_speed": kb_item.get("ego_speed", 0.0),
                "target_reasoning_text": reasoning,
            }
        )
        kept_action_covered += 1

    print(
        "[MixedTrain] "
        f"non_action_kept={kept_non_action}, "
        f"action_covered_kept={kept_action_covered}, "
        f"action_uncovered_filtered={dropped_action_uncovered}, "
        f"total={len(mixed)}"
    )
    missing = kb_by_sample_id.keys() - matched
    if missing:
        raise ValueError(f"{len(missing)} unmatched action samples, e.g. {min(missing)}")
    if len(mixed) == 0:
        raise RuntimeError(
            "Mixed records list is empty. Please verify DriveLMM path and KB coverage alignment."
        )
    return mixed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train_data", default="proposition_model/train_data.json")
    parser.add_argument("--drivelmm_train_data", default="drivelmmo1/DriveLMMo1_TRAIN.json")
    parser.add_argument("--kb_dir", default="driving_knowledge_pipeline/knowledge_bases")
    parser.add_argument("--split_output_dir", default="proposition_model/splits")
    parser.add_argument("--split_ratio", default="7:1:2")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.set_defaults(val_data=None, test_data=None)
    args = parser.parse_args()
    paths = resolve_split_paths(args)
    folder = Path(paths[0]).parent
    summary = {}
    training_ids = set()
    for name, path in zip(PARTS, paths):
        rows = load_train_samples(path)
        mixed = build_mixed_train_records(args.drivelmm_train_data, rows, name == "train")
        ids = {r["sample_id"] for r in rows}
        if name == "train":
            training_ids = ids
        keys = {frame_key(s) for s in ids}
        summary[name] = dict(samples=len(ids), frames=len(keys), scenes=len({s for s, _ in keys}),
                             auxiliary=len(mixed)-len(rows))
    counts = {}
    for path in sorted(Path(args.kb_dir).glob("*_rules.json")):
        data = json.loads(path.read_bytes())
        rules = train_rules(data["canonical_rules"], training_ids)
        counts[path.stem] = len(rules)
        write_json(folder / "train_kb" / path.name,
                   dict(data, canonical_rules=rules, num_rules=len(rules), split="train"))
    if not counts:
        raise ValueError(f"No canonical rules in {args.kb_dir}")
    summary["training_rules"] = counts
    write_json(folder / "summary.json", summary)
    write_json(PROJECT_ROOT / "outputs" / "splits.json",
               {k: os.path.relpath(v, PROJECT_ROOT) for k, v in zip(PARTS, paths)})
    print(folder)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
