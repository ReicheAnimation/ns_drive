#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Tuple


TARGET_QUESTION_PREFIXES: Tuple[str, ...] = (
    "What behavior is least likely to cause a traffic incident?",
    "What is the safest action for the ego vehicle to take in any given situation?",
    "What is the best way to avoid a collision?",
)


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_target_question(question: str) -> bool:
    q = normalize_question(question)
    return any(q.startswith(prefix) for prefix in TARGET_QUESTION_PREFIXES)


def filter_file(input_path: Path, output_path: Path) -> Tuple[int, int]:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"{input_path} is not a JSON array.")

    filtered: List[Dict[str, Any]] = []
    total = 0
    for item in data:
        if not isinstance(item, dict):
            continue
        total += 1
        question = item.get("question")
        if isinstance(question, str) and is_target_question(question):
            filtered.append(item)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)

    return total, len(filtered)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter samples by 3 action-related question templates."
    )
    parser.add_argument(
        "--train-input",
        default="drivelmmo1/DriveLMMo1_TRAIN.json",
        help="Input train json path.",
    )
    parser.add_argument(
        "--test-input",
        default="drivelmmo1/DriveLMMo1_TEST.json",
        help="Input test json path.",
    )
    parser.add_argument(
        "--train-output",
        default="drivelmmo1/DriveLMMo1_TRAIN_action_only.json",
        help="Output filtered train json path.",
    )
    parser.add_argument(
        "--test-output",
        default="drivelmmo1/DriveLMMo1_TEST_action_only.json",
        help="Output filtered test json path.",
    )
    args = parser.parse_args()

    train_input = Path(args.train_input)
    test_input = Path(args.test_input)
    train_output = Path(args.train_output)
    test_output = Path(args.test_output)

    if not train_input.exists():
        raise FileNotFoundError(f"Train input file not found: {train_input}")
    if not test_input.exists():
        raise FileNotFoundError(f"Test input file not found: {test_input}")

    train_total, train_kept = filter_file(train_input, train_output)
    test_total, test_kept = filter_file(test_input, test_output)

    print(f"Train: kept {train_kept}/{train_total} -> {train_output}")
    print(f"Test : kept {test_kept}/{test_total} -> {test_output}")


if __name__ == "__main__":
    main()
