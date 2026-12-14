"""Assign scenes before any catalog expansion. Source annotations remain local."""
from pathlib import Path
import json
from proposition_model.scene_data import split_scenes, infer_action_template_from_question, write_json


def main():
    folder = Path("drivelmmo1")
    raw = json.loads((folder / "DriveLMMo1_TRAIN.json").read_bytes())
    rows = [s for s in raw if infer_action_template_from_question(s["question"])]
    groups = split_scenes([dict(sample_id=s["idx"], images=s["image"]) for s in rows],
                          "7:1:2", 42)
    assignment = {r["sample_id"]: part for part, items in groups.items() for r in items}
    ordered = [dict(x, partition=assignment[x["idx"]]) for x in rows]
    target = folder / "DriveLMMo1_TRAIN_action_only.json"
    if target.exists() and json.loads(target.read_bytes()) != ordered:
        raise ValueError("Different input detected. Use a clean run directory.")
    write_json(target, ordered)
    print({k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    main()
