#!/usr/bin/env python3
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from driving_knowledge_pipeline.core.llm_client import OpenAIJsonClient


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def detect_question_template(question: str) -> str:
    q = normalize_question(question)
    if q.startswith("What behavior is least likely to cause a traffic incident?"):
        return "least_likely_incident"
    if q.startswith("What is the safest action for the ego vehicle to take in any given situation?"):
        return "safest_action"
    if q.startswith("What is the best way to avoid a collision?"):
        return "avoid_collision"
    return "unknown"


def parse_train_answer(answer: str) -> Tuple[str, str]:
    # Train samples store reasoning and final answer in one field.
    m = re.search(r"\*\*Final Answer\*\*\s*:\s*(.*)$", answer, flags=re.IGNORECASE | re.DOTALL)
    if m:
        reasoning = answer[: m.start()].strip()
        final_answer = m.group(1).strip()
        return reasoning, final_answer
    return answer.strip(), ""


def build_unified_sample(item: Dict[str, Any], split: str) -> Dict[str, Any]:
    question = item.get("question", "")
    question_template = detect_question_template(question)
    sample_id = item.get("idx", "")

    if split == "train":
        answer = item.get("answer", "")
        reasoning_text, final_answer = parse_train_answer(answer) if isinstance(answer, str) else ("", "")
    else:
        reasoning_text = item.get("steps", "")
        final_answer = item.get("final_answer", "")
        if not isinstance(reasoning_text, str):
            reasoning_text = ""
        if not isinstance(final_answer, str):
            final_answer = ""

    return {
        "sample_id": sample_id,
        "split": split,
        "question": question,
        "question_template": question_template,
        "reasoning_text": reasoning_text.strip(),
        "final_answer_text": final_answer.strip(),
    }


def load_catalog(catalog_path: Path) -> Dict[str, Any]:
    with catalog_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def call_json_response(
    client: OpenAIJsonClient,
    model: str,
    system_prompt: str,
    user_prompt: str,
    max_retries: int = 3,
    retry_sleep_sec: float = 1.5,
) -> Dict[str, Any]:
    for attempt in range(max_retries):
        try:
            return client.complete_json(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )
        except Exception:
            if attempt == max_retries - 1:
                raise
            time.sleep(retry_sleep_sec * (attempt + 1))
    return {}


def extract_driving_concepts(client: OpenAIJsonClient, model: str, sample: Dict[str, Any]) -> Dict[str, Any]:
    system_prompt = (
        "You are an autonomous-driving reasoning parser. "
        "Extract concise driving concepts from reasoning text. "
        "Return strict JSON."
    )
    user_prompt = f"""
Task:
Extract candidate driving concepts from this reasoning chain.

Input JSON:
{json.dumps(sample, ensure_ascii=False)}

Output JSON format:
{{
  "concepts": [
    {{
      "phrase": "original short phrase from text",
      "normalized_concept": "canonical concise concept",
      "concept_type": "object|position|state|risk|action_feasibility|decision_hint",
      "explanation": "short natural language explanation"
    }}
  ]
}}

Rules:
- Keep 3-12 concepts if possible.
- Focus on safety-relevant concepts only.
- Do not include generic phrases like "the situation", "the image".
- Keep normalized_concept reusable across samples.
""".strip()
    return call_json_response(client, model, system_prompt, user_prompt)


def map_concepts_to_propositions(
    client: OpenAIJsonClient,
    model: str,
    sample: Dict[str, Any],
    concepts_json: Dict[str, Any],
    catalog: Dict[str, Any],
) -> Dict[str, Any]:
    system_prompt = (
        "You map driving concepts into a controlled proposition catalog. "
        "Return strict JSON only."
    )
    user_prompt = f"""
Task:
Map concepts to proposition names from the provided catalog.

Sample:
{json.dumps(sample, ensure_ascii=False)}

Concept candidates:
{json.dumps(concepts_json, ensure_ascii=False)}

Catalog:
{json.dumps(catalog, ensure_ascii=False)}

Output JSON format:
{{
  "propositions": [
    {{
      "name": "must be one of catalog proposition names",
      "explanation": "natural language explanation for this sample",
      "evidence": "short quote or paraphrase from reasoning",
      "confidence": 0.0
    }}
  ],
  "decision_proposition": {{
    "name": "one decision-type proposition name",
    "explanation": "why final decision is this action"
  }}
}}

Rules:
- Use only catalog proposition names.
- Include 2-8 propositions.
- Ensure at least one decision proposition exists and aligns with final_answer_text.
- Confidence in [0,1].
- Explanations should be concise and specific to this sample.
""".strip()
    return call_json_response(client, model, system_prompt, user_prompt)


def validate_mapping(mapping: Dict[str, Any], catalog_names: set) -> Dict[str, Any]:
    propositions = mapping.get("propositions", [])
    if not isinstance(propositions, list):
        propositions = []

    cleaned: List[Dict[str, Any]] = []
    seen = set()
    for p in propositions:
        if not isinstance(p, dict):
            continue
        name = p.get("name", "")
        if not isinstance(name, str) or name not in catalog_names:
            continue
        if name in seen:
            continue
        seen.add(name)
        explanation = p.get("explanation", "")
        evidence = p.get("evidence", "")
        confidence = p.get("confidence", 0.0)
        if not isinstance(explanation, str):
            explanation = ""
        if not isinstance(evidence, str):
            evidence = ""
        if not isinstance(confidence, (int, float)):
            confidence = 0.0
        confidence = max(0.0, min(1.0, float(confidence)))
        cleaned.append(
            {
                "name": name,
                "explanation": explanation.strip(),
                "evidence": evidence.strip(),
                "confidence": confidence,
            }
        )

    decision = mapping.get("decision_proposition", {})
    if not isinstance(decision, dict):
        decision = {}
    decision_name = decision.get("name", "")
    decision_explanation = decision.get("explanation", "")
    if not isinstance(decision_name, str) or decision_name not in catalog_names:
        decision_name = ""
    if not isinstance(decision_explanation, str):
        decision_explanation = ""

    return {
        "propositions": cleaned,
        "decision_proposition": {
            "name": decision_name,
            "explanation": decision_explanation.strip(),
        },
    }


def read_dataset(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a JSON array.")
    return data


def process_split(
    client: OpenAIJsonClient,
    model: str,
    split: str,
    input_path: Path,
    output_path: Path,
    catalog: Dict[str, Any],
    max_samples: Optional[int],
    sleep_sec: float,
) -> Dict[str, Any]:
    raw_data = read_dataset(input_path)
    if max_samples is not None:
        raw_data = raw_data[:max_samples]

    catalog_names = {p["name"] for p in catalog.get("propositions", []) if isinstance(p, dict) and "name" in p}
    results: List[Dict[str, Any]] = []

    for idx, item in enumerate(raw_data, start=1):
        unified = build_unified_sample(item, split=split)

        concepts = extract_driving_concepts(client, model, unified)
        mapping = map_concepts_to_propositions(client, model, unified, concepts, catalog)
        validated = validate_mapping(mapping, catalog_names)

        case_output = {
            "sample_id": unified["sample_id"],
            "split": split,
            "question_template": unified["question_template"],
            "final_answer_text": unified["final_answer_text"],
            "propositions": validated["propositions"],
            "decision_proposition": validated["decision_proposition"],
        }
        results.append(case_output)

        if sleep_sec > 0:
            time.sleep(sleep_sec)

        if idx % 20 == 0:
            print(f"[{split}] processed {idx}/{len(raw_data)} samples")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "split": split,
                "input_file": str(input_path),
                "catalog_version": catalog.get("version", ""),
                "num_cases": len(results),
                "cases": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    return {"split": split, "processed": len(results), "output_file": str(output_path)}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="OpenAI-compatible pipeline for driving concept extraction and proposition mapping."
    )
    parser.add_argument("--train-input", default="drivelmmo1/DriveLMMo1_TRAIN_action_only.json")
    parser.add_argument("--test-input", default="drivelmmo1/DriveLMMo1_TEST_action_only.json")
    parser.add_argument("--catalog", default="driving_knowledge_pipeline/proposition_catalog_v1.json")
    parser.add_argument("--train-output", default="driving_knowledge_pipeline/train_case_propositions.json")
    parser.add_argument("--test-output", default="driving_knowledge_pipeline/test_case_propositions.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--sleep-sec", type=float, default=0.2)
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="If set, process test split in addition to train split.",
    )
    args = parser.parse_args()

    client = OpenAIJsonClient(model=args.model)
    catalog = load_catalog(Path(args.catalog))

    train_report = process_split(
        client=client,
        model=args.model,
        split="train",
        input_path=Path(args.train_input),
        output_path=Path(args.train_output),
        catalog=catalog,
        max_samples=args.max_train_samples,
        sleep_sec=args.sleep_sec,
    )
    print("Done.")
    reports: Dict[str, Any] = {"train": train_report}

    if args.include_test:
        test_report = process_split(
            client=client,
            model=args.model,
            split="test",
            input_path=Path(args.test_input),
            output_path=Path(args.test_output),
            catalog=catalog,
            max_samples=args.max_test_samples,
            sleep_sec=args.sleep_sec,
        )
        reports["test"] = test_report

    print(json.dumps(reports, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
