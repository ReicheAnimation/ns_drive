#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Any


def normalize_question(text: str) -> str:
    """Normalize whitespace so formatting differences don't split templates."""
    return re.sub(r"\s+", " ", text).strip()


def collect_templates_from_file(
    file_path: Path,
    template_stats: Dict[str, Dict[str, Any]],
) -> int:
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"{file_path} 不是 JSON 数组，无法按样本提取 question 字段。")

    question_count = 0
    for item in data:
        if not isinstance(item, dict):
            continue

        question = item.get("question")
        if not isinstance(question, str):
            continue

        normalized = normalize_question(question)
        if not normalized:
            continue

        question_count += 1
        if normalized not in template_stats:
            template_stats[normalized] = {
                "template": normalized,
                "count": 0,
                "raw_examples": [],
            }

        template_stats[normalized]["count"] += 1

        # Keep a few raw examples for reference.
        raw_examples: List[str] = template_stats[normalized]["raw_examples"]
        if question not in raw_examples and len(raw_examples) < 5:
            raw_examples.append(question)

    return question_count


def main() -> None:
    parser = argparse.ArgumentParser(
        description="统计多个 JSON 文件中 question 字段的模板数量，并导出模板列表。"
    )
    parser.add_argument(
        "--input",
        nargs="+",
        required=False,
        default=[
            "drivelmmo1/DriveLMMo1_TRAIN.json",
            "drivelmmo1/DriveLMMo1_TEST.json",
        ],
        help="输入 JSON 文件路径（可传多个）。",
    )
    parser.add_argument(
        "--output",
        required=False,
        default="drivelmmo1/question_templates.json",
        help="输出模板 JSON 文件路径。",
    )
    args = parser.parse_args()

    input_paths = [Path(p) for p in args.input]
    for p in input_paths:
        if not p.exists():
            raise FileNotFoundError(f"输入文件不存在: {p}")

    template_stats: Dict[str, Dict[str, Any]] = {}
    total_questions = 0

    for file_path in input_paths:
        total_questions += collect_templates_from_file(file_path, template_stats)

    templates = sorted(
        template_stats.values(),
        key=lambda x: (-x["count"], x["template"]),
    )

    output_data = {
        "input_files": [str(p) for p in input_paths],
        "total_questions": total_questions,
        "total_templates": len(templates),
        "templates": templates,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"Total questions: {total_questions}")
    print(f"Total templates: {len(templates)}")
    print(f"Templates saved to: {output_path}")


if __name__ == "__main__":
    main()
