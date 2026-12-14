#!/usr/bin/env python3
"""Build training data from pipeline rule outputs + original dataset.

Usage:
    python proposition_model/data_builder.py \
        --catalog  driving_knowledge_pipeline/proposition_catalog_runtime.json \
        --kb-dir   driving_knowledge_pipeline/knowledge_bases \
        --train-data drivelmmo1/DriveLMMo1_TRAIN_action_only.json \
        --output   proposition_model/train_data.json \
        --prop-vocab-output proposition_model/prop_vocab.json
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple


TEMPLATE_NAMES = ["avoid_collision", "least_likely_incident", "safest_action"]
TEMPLATE_TO_ID = {name: i for i, name in enumerate(TEMPLATE_NAMES)}

QUESTION_TEXTS = [
    "What is the best way to avoid a collision?",
    "What behavior is least likely to cause a traffic incident?",
    "What is the safest action for the ego vehicle to take in any given situation?",
]


def _extract_speed_from_reasoning(answer: str) -> float:
    match = re.search(r"(\d+\.?\d*)\s*km/h", answer)
    return float(match.group(1)) if match else 0.0


def build_prop_vocab(catalog: Dict[str, Any]) -> Tuple[List[Dict], Dict[str, int]]:
    vocab: List[Dict[str, Any]] = []
    for p in catalog.get("propositions", []):
        # Scene-only label space: exclude ego/bridge/decision propositions.
        if p.get("type") == "scene":
            vocab.append({
                "id": len(vocab),
                "name": p["name"],
                "type": p["type"],
                "definition": p.get("definition", ""),
            })
    name2id = {p["name"]: p["id"] for p in vocab}
    return vocab, name2id


def collect_rule_annotations(
    kb_dir: Path,
    name2id: Dict[str, int],
) -> Tuple[Dict[Tuple[str, str], Set[str]], Dict[Tuple[str, str], List[str]]]:
    sample_props: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    sample_rules: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    for template in TEMPLATE_NAMES:
        rules_file = kb_dir / f"{template}_rules.json"
        if not rules_file.exists():
            continue
        data = json.loads(rules_file.read_text(encoding="utf-8"))
        for rule in data.get("canonical_rules", []):
            rule_id = rule["rule_id"]
            if_props = rule.get("if", [])
            for sample_id in rule.get("source_samples", []):
                key = (sample_id, template)
                for pname in if_props:
                    if pname in name2id:
                        sample_props[key].add(pname)
                sample_rules[key].append(rule_id)
    return sample_props, sample_rules


def main() -> None:
    parser = argparse.ArgumentParser(description="Build proposition model training data.")
    parser.add_argument("--catalog", default="driving_knowledge_pipeline/proposition_catalog_runtime.json")
    parser.add_argument("--kb-dir", default="driving_knowledge_pipeline/knowledge_bases")
    parser.add_argument("--train-data", default="drivelmmo1/DriveLMMo1_TRAIN_action_only.json")
    parser.add_argument("--output", default="proposition_model/train_data.json")
    parser.add_argument("--prop-vocab-output", default="proposition_model/prop_vocab.json")
    args = parser.parse_args()

    catalog = json.loads(Path(args.catalog).read_text(encoding="utf-8"))
    vocab, name2id = build_prop_vocab(catalog)

    raw_dataset = json.loads(Path(args.train_data).read_text(encoding="utf-8"))
    sample_map: Dict[str, Dict[str, Any]] = {}
    skipped_raw_invalid = 0
    for item in raw_dataset:
        if not isinstance(item, dict):
            skipped_raw_invalid += 1
            continue
        sample_id = item.get("idx", "")
        images = item.get("image", [])
        if not isinstance(sample_id, str) or not sample_id.strip():
            skipped_raw_invalid += 1
            continue
        if not isinstance(images, list):
            skipped_raw_invalid += 1
            continue
        if sample_id in sample_map:
            raise ValueError(f"Duplicate source ID: {sample_id}")
        speed = _extract_speed_from_reasoning(item.get("answer", ""))
        sample_map[sample_id] = {
            "images": images,
            "speed": speed,
            "partition": item.get("partition"),
        }

    sample_props, sample_rules = collect_rule_annotations(Path(args.kb_dir), name2id)

    samples: List[Dict[str, Any]] = []
    skipped_missing_image_index = 0
    skipped_invalid_image_list = 0
    for (sample_id, template), prop_names in sample_props.items():
        if sample_id not in sample_map:
            # Rule sample id not found in dataset image index -> skip by design.
            skipped_missing_image_index += 1
            continue
        info = sample_map[sample_id]
        if not isinstance(info.get("images"), list) or len(info["images"]) != 6:
            skipped_invalid_image_list += 1
            continue
        prop_ids = sorted(name2id[n] for n in prop_names)
        samples.append({
            "sample_id": sample_id,
            "question_template": template,
            "question_template_id": TEMPLATE_TO_ID[template],
            "images": info["images"],
            "ego_speed": info["speed"],
            "partition": info["partition"],
            "target_prop_ids": prop_ids,
            "target_prop_names": sorted(prop_names),
            "source_rule_ids": sorted(set(sample_rules[(sample_id, template)])),
        })

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({
            "num_samples": len(samples),
            "num_propositions": len(vocab),
            "question_templates": TEMPLATE_NAMES,
            "question_texts": QUESTION_TEXTS,
            "data_validation": {
                "raw_records_skipped_invalid": skipped_raw_invalid,
                "rule_records_skipped_missing_image_index": skipped_missing_image_index,
                "records_skipped_invalid_image_list": skipped_invalid_image_list,
            },
            "samples": samples,
        }, f, ensure_ascii=False, indent=2)

    with open(args.prop_vocab_output, "w", encoding="utf-8") as f:
        json.dump({
            "num_propositions": len(vocab),
            "propositions": vocab,
        }, f, ensure_ascii=False, indent=2)

    print(f"Built {len(samples)} training samples with {len(vocab)} propositions (scene-only)")
    print(
        "Validation stats: "
        f"raw_invalid={skipped_raw_invalid}, "
        f"missing_image_index={skipped_missing_image_index}, "
        f"invalid_image_list={skipped_invalid_image_list}"
    )


if __name__ == "__main__":
    main()
