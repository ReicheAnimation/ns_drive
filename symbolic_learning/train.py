"""Fit utilities from training-only productions and export planner decisions."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from proposition_model.scene_data import PARTS, load_train_samples, validate_splits, write_json
from .actr_multihop import (
    ACTRReasoner, Hyperparams, TEMPLATES, initial_utilities, load_production_rules, run_experiment,
)
from .rule_utility_learn import Case

DATA = Path("driving_knowledge_pipeline")


def read(path):
    return json.loads(path.read_bytes())


def records(folder):
    shards = sorted(folder.glob("*-of-*.jsonl"))
    expected = int(shards[0].stem.split("-of-")[1]) if shards else 0
    if not expected or [x.name for x in shards] != [
            f"{i:04d}-of-{expected:04d}.jsonl" for i in range(expected)]:
        raise ValueError(f"Missing or mixed prediction shards in {folder}")
    for path in shards:
        with path.open(encoding="utf8") as f:
            for line in f:
                yield json.loads(line)


def prepare(cache, output, k):
    paths = read(Path("outputs/splits.json"))
    parts = {name: load_train_samples(paths[name]) for name in PARTS}
    validate_splits(parts)
    training = {row["sample_id"] for row in parts["train"]}
    kb = Path(paths["train"]).parent / "train_kb"
    types = {x["name"]: x["type"] for x in read(DATA / "proposition_catalog_runtime.json")["propositions"]}
    allowed = {}
    gold = defaultdict(set)
    for template in TEMPLATES:
        file = f"{template}_rules.json"
        # Full annotations are used solely as evaluation and supervision labels.
        for r in read(DATA / "knowledge_bases" / file)["canonical_rules"]:
            for sid in r["source_samples"]:
                gold[sid, template].add(r["then"])
        counts = Counter()
        for rule in read(kb / file)["canonical_rules"]:
            sources = set(rule["source_samples"])
            if not sources or not sources <= training:
                raise ValueError(f"Unverified rule provenance: {file} {rule['rule_id']}")
            counts.update({x for x in rule["if"] if types.get(x) == "scene"})
        if not counts:
            raise ValueError(f"No training productions for {template}")
        allowed[template] = sorted(counts, key=lambda x: (-counts[x], x))[:k]
    write_json(output / "gates.json", allowed)
    rules = load_production_rules(kb, types, {k: frozenset(v) for k, v in allowed.items()})
    predictions = {}
    for row in records(cache / "cases"):
        sid = row["sample_id"]
        if sid in predictions:
            raise ValueError(f"Duplicate prediction for {sid}")
        predictions[sid] = row
    splits = {k: [] for k in PARTS}
    for part, items in parts.items():
        for item in items:
            sid, template = item["sample_id"], item["question_template"]
            prediction = predictions.pop(sid)
            if prediction["split"] != part or not gold[sid, template]:
                raise ValueError(f"Missing gold decision or split mismatch for {sid}")
            splits[part].append(Case(sid, template, part, frozenset(prediction["predicted_concepts"]),
                                     frozenset(gold[sid, template])))
    if predictions:
        raise ValueError("Unexpected predictions, regenerate cache for this split")
    return rules, splits


def export_decisions(cache, output, rules, hp):
    reasoner = ACTRReasoner(rules)
    best = read(output / "best_utilities.json")["utilities"]
    zero = initial_utilities(rules)
    rng = np.random.default_rng(hp.seed + 1)
    frames = {}
    for row in records(cache / "planner"):
        token = row["sample_token"]
        feature = cache / "features" / row["version"] / (token + ".pt")
        if token in frames or not feature.is_file() or set(row["predictions"]) != set(TEMPLATES):
            raise ValueError(f"Duplicate frame, missing feature or incomplete templates for {token}")
        frames[token] = row
    if not frames:
        raise ValueError("Empty planner predictions")
    for mode in ("best", "zero"):
        rows = []
        for token, row in sorted(frames.items()):
            decisions = {}
            for template in TEMPLATES:
                case = Case(token, template, "inference", frozenset(row["predictions"][template]), frozenset())
                trace = (reasoner.reason(case, best, "argmax") if mode == "best"
                         else reasoner.reason(case, zero, "sampling", rng))
                decisions[template] = trace.prediction
            rows.append(dict(sample_token=token, scene_token=row["scene_token"], decisions=decisions))
        write_json(output / f"{mode}.json", dict(templates=list(TEMPLATES), records=rows))
    print(f"Exported {len(frames)} frames per decision regime")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/cache"))
    parser.add_argument("--output", type=Path, default=Path("outputs/symbolic"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.top_k, args.epochs) < 1:
        parser.error("epochs and top-k must be positive")
    hp = Hyperparams(epochs=args.epochs, top_k=args.top_k, seed=args.seed)
    rules, cases = prepare(args.cache, args.output, args.top_k)
    run_experiment(hp, rules, cases, args.output)
    export_decisions(args.cache, args.output, rules, hp)


if __name__ == "__main__":
    main()
