#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from driving_knowledge_pipeline.core.common import (
    apply_new_propositions,
    count_catalog_types,
    get_catalog_type_limits,
    is_catalog_full,
    load_catalog,
    read_dataset,
)
from driving_knowledge_pipeline.core.llm_client import OpenAIJsonClient
from driving_knowledge_pipeline.skills import (
    CatalogExtensionRecommenderSkill,
    CatalogGateSkill,
    ChainFormalizerSkill,
    DecisionGrounderSkill,
    DrivingConceptExtractorSkill,
    PropositionAttributionSkill,
    QualityAuditorSkill,
    RuleDeduplicatorSkill,
    SampleNormalizerSkill,
)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def read_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, dict) else {}


def render_progress(current: int, total: int, width: int = 30) -> None:
    if total <= 0:
        return
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    print(f"\r[train] {current}/{total} |{bar}| {ratio * 100:6.2f}%", end="", flush=True)


def split_by_question_template(items: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for item in items:
        template = item.get("question_template", "unknown")
        if not isinstance(template, str) or not template:
            template = "unknown"
        grouped.setdefault(template, []).append(item)
    return grouped


def load_existing_cases(path: Path) -> List[Dict[str, Any]]:
    payload = read_json_if_exists(path)
    cases = payload.get("cases", [])
    return cases if isinstance(cases, list) else []


def load_processed_ids(path: Path, existing_cases: List[Dict[str, Any]]) -> List[str]:
    payload = read_json_if_exists(path)
    processed_ids = payload.get("processed_sample_ids", [])
    ids = {
        case.get("sample_id", "")
        for case in existing_cases
        if isinstance(case, dict) and isinstance(case.get("sample_id", ""), str) and case.get("sample_id", "")
    }
    ids.update(
        sample_id
        for sample_id in processed_ids
        if isinstance(sample_id, str) and sample_id.strip()
    )
    return sorted(ids)


def save_processed_ids(path: Path, processed_ids: List[str]) -> None:
    write_json(
        path,
        {
            "num_processed_samples": len(processed_ids),
            "processed_sample_ids": processed_ids,
        },
    )


def normalize_sample_id(sample_id: Any) -> str:
    if isinstance(sample_id, str):
        return sample_id.strip()
    if sample_id is None:
        return ""
    return str(sample_id).strip()


def is_content_filter_error(exc: Exception) -> bool:
    message = str(exc)
    if "content_filter" in message or "ResponsibleAIPolicyViolation" in message:
        return True

    response = getattr(exc, "response", None)
    if response is not None:
        try:
            body = getattr(response, "text", None)
            if isinstance(body, str) and (
                "content_filter" in body or "ResponsibleAIPolicyViolation" in body
            ):
                return True
        except Exception:
            pass

    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        body_text = json.dumps(body, ensure_ascii=False)
        if "content_filter" in body_text or "ResponsibleAIPolicyViolation" in body_text:
            return True

    return False


def load_skipped_samples(path: Path) -> List[Dict[str, Any]]:
    payload = read_json_if_exists(path)
    items = payload.get("skipped_samples", [])
    if not isinstance(items, list):
        return []

    cleaned: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        sample_id = normalize_sample_id(item.get("sample_id", ""))
        if not sample_id:
            continue
        cleaned.append(
            {
                "sample_id": sample_id,
                "question_template": item.get("question_template", "unknown")
                if isinstance(item.get("question_template", "unknown"), str)
                else "unknown",
                "stage": item.get("stage", "unknown") if isinstance(item.get("stage", "unknown"), str) else "unknown",
                "error_type": item.get("error_type", "") if isinstance(item.get("error_type", ""), str) else "",
                "error_message": item.get("error_message", "") if isinstance(item.get("error_message", ""), str) else "",
                "timestamp": item.get("timestamp", "") if isinstance(item.get("timestamp", ""), str) else "",
            }
        )
    return cleaned


def save_skipped_samples(path: Path, skipped_samples: List[Dict[str, Any]]) -> None:
    unique_by_id: Dict[str, Dict[str, Any]] = {}
    for item in skipped_samples:
        if not isinstance(item, dict):
            continue
        sample_id = normalize_sample_id(item.get("sample_id", ""))
        if not sample_id:
            continue
        normalized_item = dict(item)
        normalized_item["sample_id"] = sample_id
        unique_by_id[sample_id] = normalized_item

    ordered_items = [unique_by_id[sample_id] for sample_id in sorted(unique_by_id)]
    write_json(
        path,
        {
            "num_skipped_samples": len(ordered_items),
            "skip_reason": "azure_openai_content_filter",
            "skipped_sample_ids": [item["sample_id"] for item in ordered_items],
            "skipped_samples": ordered_items,
        },
    )


def build_skip_record(
    sample_id: Any,
    question_template: str,
    stage: str,
    exc: Exception,
) -> Dict[str, Any]:
    return {
        "sample_id": normalize_sample_id(sample_id),
        "question_template": question_template or "unknown",
        "stage": stage,
        "error_type": exc.__class__.__name__,
        "error_message": type(exc).__name__,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Driving knowledge harness with dynamic catalog expansion.")
    parser.add_argument("--train-input", default="drivelmmo1/DriveLMMo1_TRAIN_action_only.json")
    parser.add_argument("--catalog", default="driving_knowledge_pipeline/proposition_catalog_v1.json")
    parser.add_argument(
        "--runtime-catalog-output",
        default="driving_knowledge_pipeline/proposition_catalog_runtime.json",
    )
    parser.add_argument("--case-output", default="driving_knowledge_pipeline/train_skill_cases.json")
    parser.add_argument("--rules-output", default="driving_knowledge_pipeline/train_canonical_rules.json")
    parser.add_argument(
        "--catalog-suggestions-output",
        default="driving_knowledge_pipeline/catalog_extension_suggestions.json",
    )
    parser.add_argument(
        "--kb-output-dir",
        default="driving_knowledge_pipeline/knowledge_bases",
    )
    parser.add_argument("--summary-output", default="driving_knowledge_pipeline/train_harness_summary.json")
    parser.add_argument("--processed-ids-file", default="driving_knowledge_pipeline/processed_sample_ids.json")
    parser.add_argument(
        "--skipped-samples-file",
        default="driving_knowledge_pipeline/content_filter_skipped_samples.json",
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument(
        "--num-samples", type=int, default=None,
        help="Alias of --max-train-samples.",
    )
    parser.add_argument(
        "--scene-gap-priority-threshold", type=int, default=5,
    )
    parser.add_argument("--sleep-sec", type=float, default=0.2)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument(
        "--enable-audit",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable the quality-auditor LLM call (enabled by default; use --no-enable-audit to disable).",
    )
    args = parser.parse_args()

    llm_client = OpenAIJsonClient(model=args.model)

    # ---- Load data ----
    catalog = load_catalog(Path(args.catalog))
    runtime_catalog_path = Path(args.runtime_catalog_output)
    if runtime_catalog_path.exists():
        runtime_catalog = load_catalog(runtime_catalog_path)
        if len(runtime_catalog.get("propositions", [])) >= len(catalog.get("propositions", [])):
            catalog = runtime_catalog
            print(f"Resumed catalog from {runtime_catalog_path} "
                  f"({len(catalog.get('propositions', []))} propositions)")

    dataset = read_dataset(Path(args.train_input))
    if not dataset or any(item.get("partition") not in {"train", "val", "test"} for item in dataset):
        raise ValueError("Run python -m driving_knowledge_pipeline.prepare first")
    from proposition_model.scene_data import validate_splits, PARTS
    validate_splits({k: [dict(sample_id=r["idx"], images=r["image"]) for r in dataset
                         if r["partition"] == k] for k in PARTS})
    dataset.sort(key=lambda item: item["partition"] != "train")
    sample_limit = args.num_samples if args.num_samples is not None else args.max_train_samples
    if sample_limit is not None:
        dataset = dataset[:sample_limit]
    requested_dataset_size = len(dataset)

    # ---- Init skills ----
    normalizer = SampleNormalizerSkill(split="train")
    concept_extractor = DrivingConceptExtractorSkill(llm_client)
    proposition_mapper = PropositionAttributionSkill(llm_client, catalog)
    catalog_gate = CatalogGateSkill(llm_client, catalog)
    decision_grounder = DecisionGrounderSkill(llm_client, catalog)
    chain_formalizer = ChainFormalizerSkill(llm_client, catalog)
    quality_auditor = QualityAuditorSkill(llm_client)
    rule_deduplicator = RuleDeduplicatorSkill()
    catalog_extension = CatalogExtensionRecommenderSkill(llm_client, catalog)

    # ---- Resume state ----
    existing_cases = load_existing_cases(Path(args.case_output))
    processed_ids = load_processed_ids(Path(args.processed_ids_file), existing_cases)
    processed_id_set = set(processed_ids)
    skipped_samples = load_skipped_samples(Path(args.skipped_samples_file))
    skipped_sample_map: Dict[str, Dict[str, Any]] = {
        item["sample_id"]: item
        for item in skipped_samples
        if isinstance(item, dict) and item.get("sample_id")
    }
    skipped_id_set = set(skipped_sample_map)
    existing_case_map: Dict[str, Dict[str, Any]] = {
        case["sample_id"]: case
        for case in existing_cases
        if isinstance(case, dict) and isinstance(case.get("sample_id", ""), str) and case.get("sample_id", "")
    }
    all_unmapped: List[Dict[str, Any]] = []
    catalog_update_log: List[Dict[str, Any]] = []

    for case in existing_case_map.values():
        for unmapped in case.get("unmapped_concepts", []):
            if not isinstance(unmapped, dict):
                continue
            phrase = unmapped.get("phrase", "")
            reason = unmapped.get("reason", "")
            if isinstance(phrase, str) and isinstance(reason, str) and phrase.strip():
                all_unmapped.append({
                    "sample_id": case.get("sample_id", ""),
                    "question_template": case.get("question_template", "unknown"),
                    "phrase": phrase.strip(),
                    "reason": reason.strip(),
                })

    pending_dataset = [
        item for item in dataset
        if isinstance(item, dict)
        and normalize_sample_id(item.get("idx", "")) not in processed_id_set
        and normalize_sample_id(item.get("idx", "")) not in skipped_id_set
    ]
    total_samples = len(pending_dataset)
    skipped_processed_samples = requested_dataset_size - total_samples - len(skipped_id_set.intersection(
        {
            normalize_sample_id(item.get("idx", ""))
            for item in dataset
            if isinstance(item, dict)
        }
    ))
    skipped_content_filter_samples = len(skipped_id_set.intersection(
        {
            normalize_sample_id(item.get("idx", ""))
            for item in dataset
            if isinstance(item, dict)
        }
    ))
    if total_samples:
        render_progress(0, total_samples)

    # ==================================================================
    # MAIN LOOP  - sequential, with real dynamic catalog expansion
    # ==================================================================
    for index, item in enumerate(pending_dataset, start=1):
        sample_id = normalize_sample_id(item.get("idx", ""))
        normalized_sample: Optional[Dict[str, Any]] = None
        try:
            # ---- Step 1: Normalize ----
            normalizer.split = item["partition"]
            normalized_sample = normalizer.run({"item": item})["normalized_sample"]
            sample_id = normalize_sample_id(normalized_sample.get("sample_id", sample_id))
            question_template = normalized_sample.get("question_template", "unknown")
            if not isinstance(question_template, str) or not question_template:
                question_template = "unknown"

            # ---- Step 2: Extract concepts (LLM call #1) ----
            concepts = concept_extractor.run({"normalized_sample": normalized_sample})["concepts"]

            # ---- Step 3: Map concepts + coverage check (LLM call #2) ----
            proposition_result = proposition_mapper.run({
                "normalized_sample": normalized_sample,
                "concepts": concepts,
            })

            # ---- Step 4: Dynamic catalog expansion ----
            accepted_new: List[Dict[str, Any]] = []
            rejected_new: List[Dict[str, Any]] = []
            proposed_new = proposition_result.get("proposed_new_propositions", [])

            catalog_saturated = is_catalog_full(catalog)

            if item["partition"] == "train" and proposed_new and not catalog_saturated:
                # Step 4a: LLM gate validation (LLM call #3)
                gate_result = catalog_gate.run({"proposals": proposed_new})
                gate_accepted = gate_result["accepted"]
                rejected_new = gate_result["rejected"]

                if gate_accepted:
                    # Step 4b: Inject accepted propositions into catalog
                    accepted_new, inject_rejected = apply_new_propositions(
                        catalog=catalog,
                        proposed_new=gate_accepted,
                    )
                    rejected_new.extend(inject_rejected)

                    if accepted_new:
                        # Refresh all skills that hold catalog references
                        proposition_mapper.refresh_catalog(catalog)
                        catalog_gate.refresh_catalog(catalog)
                        decision_grounder = DecisionGrounderSkill(llm_client, catalog)
                        chain_formalizer = ChainFormalizerSkill(llm_client, catalog)
                        catalog_extension = CatalogExtensionRecommenderSkill(llm_client, catalog)

                        catalog_update_log.append({
                            "sample_id": normalized_sample["sample_id"],
                            "accepted": accepted_new,
                            "rejected_count": len(rejected_new),
                            "catalog_counts": count_catalog_types(catalog),
                        })

                        # Add accepted propositions to this case's proposition list
                        for prop in accepted_new:
                            proposition_result["propositions"].append({
                                "name": prop["name"],
                                "explanation": prop.get("definition", ""),
                                "evidence": ", ".join(prop.get("supporting_concepts", [])),
                                "confidence": 0.8,
                            })

            # ---- Step 5: Ground decision (LLM call #4) ----
            decision_proposition = decision_grounder.run({
                "normalized_sample": normalized_sample,
            })["decision_proposition"]

            # ---- Step 6: Formalize chains (LLM call #5) ----
            chains = chain_formalizer.run({
                "normalized_sample": normalized_sample,
                "propositions": proposition_result["propositions"],
                "decision_proposition": decision_proposition,
            })["chains"]

            # ---- Step 7: Optional audit ----
            if args.enable_audit:
                audit = quality_auditor.run({
                    "normalized_sample": normalized_sample,
                    "propositions": proposition_result["propositions"],
                    "decision_proposition": decision_proposition,
                    "chains": chains,
                })["audit"]
            else:
                audit = {"score": 0.0, "issues": [], "summary": "Audit disabled."}

            # ---- Assemble case output ----
            case_output: Dict[str, Any] = {
                "sample_id": normalized_sample["sample_id"],
                "question_template": normalized_sample["question_template"],
                "final_answer_text": normalized_sample["final_answer_text"],
                "normalized_sample": normalized_sample,
                "concepts": concepts,
                "propositions": proposition_result["propositions"],
                "unmapped_concepts": proposition_result["unmapped_concepts"],
                "proposed_new_propositions": proposed_new,
                "accepted_new_propositions": accepted_new,
                "rejected_new_propositions": rejected_new,
                "decision_proposition": decision_proposition,
                "chains": chains,
                "audit": audit,
            }

            # ---- Checkpoint ----
            existing_case_map[normalized_sample["sample_id"]] = case_output
            processed_id_set.add(normalized_sample["sample_id"])

            # Only collect unmapped concepts when the catalog still has room to expand.
            # Once every expandable type is saturated there is no point accumulating
            # unmapped items that could never be turned into new propositions.
            if not catalog_saturated:
                for um in proposition_result["unmapped_concepts"]:
                    if isinstance(um, dict):
                        phrase = um.get("phrase", "")
                        reason = um.get("reason", "")
                        if isinstance(phrase, str) and isinstance(reason, str) and phrase.strip():
                            all_unmapped.append({
                                "sample_id": normalized_sample["sample_id"],
                                "question_template": normalized_sample["question_template"],
                                "phrase": phrase.strip(),
                                "reason": reason.strip(),
                            })
        except Exception as exc:
            is_json_error = isinstance(exc, json.JSONDecodeError)
            if not is_content_filter_error(exc) and not is_json_error:
                raise

            question_template = "unknown"
            if normalized_sample and isinstance(normalized_sample.get("question_template", ""), str):
                question_template = normalized_sample.get("question_template", "unknown") or "unknown"
            skip_reason = "LLM returned invalid JSON after retries" if is_json_error else "Azure/OpenAI content filter"
            skip_record = build_skip_record(
                sample_id=sample_id,
                question_template=question_template,
                stage="sample_processing",
                exc=exc,
            )
            skipped_sample_map[skip_record["sample_id"]] = skip_record
            skipped_id_set.add(skip_record["sample_id"])
            save_skipped_samples(Path(args.skipped_samples_file), list(skipped_sample_map.values()))
            print(
                f"\n[skip] sample_id={skip_record['sample_id']} skipped due to {skip_reason}"
            )
        finally:
            if index % max(1, args.checkpoint_every) == 0 or index == total_samples:
                case_outputs_list = list(existing_case_map.values())
                write_json(Path(args.case_output), {
                    "split": "train",
                    "catalog_version": catalog.get("version", ""),
                    "num_cases": len(case_outputs_list),
                    "cases": case_outputs_list,
                })
                write_json(runtime_catalog_path, catalog)
                save_processed_ids(
                    Path(args.processed_ids_file),
                    sorted(processed_id_set),
                )
                save_skipped_samples(Path(args.skipped_samples_file), list(skipped_sample_map.values()))

            if args.sleep_sec > 0:
                time.sleep(args.sleep_sec)

            render_progress(index, total_samples)

    if total_samples:
        print()

    # ==================================================================
    # AGGREGATION PHASE
    # ==================================================================
    case_outputs = list(existing_case_map.values())

    avg_audit = 0.0
    if case_outputs:
        avg_audit = sum(c["audit"]["score"] for c in case_outputs) / len(case_outputs)

    cases_by_template = split_by_question_template(case_outputs)
    unmapped_by_template = split_by_question_template(all_unmapped)
    kb_output_dir = Path(args.kb_output_dir)
    knowledge_bases: Dict[str, Any] = {}

    for question_template in sorted(cases_by_template):
        template_cases = cases_by_template[question_template]
        template_rules = rule_deduplicator.run(
            {"case_outputs": template_cases, "catalog": catalog}
        )["canonical_rules"]
        template_unmapped = unmapped_by_template.get(question_template, [])
        prioritize_scene_gaps = len(template_unmapped) >= args.scene_gap_priority_threshold
        priority_reason = (
            f"KB '{question_template}' has {len(template_unmapped)} unmapped concepts "
            f"(>= threshold {args.scene_gap_priority_threshold}); prioritize scene propositions."
            if prioritize_scene_gaps
            else f"KB '{question_template}': {len(template_unmapped)} unmapped concepts, standard mode."
        )

        # Skip the LLM extension call entirely when the catalog is already full  -         # no new propositions can be accepted regardless of what the LLM suggests,
        # and all_unmapped will also be empty in that scenario.
        if is_catalog_full(catalog):
            template_suggestions = []
            template_priority = {
                "applied": False,
                "reason": "Catalog is saturated (all expandable types at limit); extension skipped.",
            }
        else:
            catalog_ext_result = catalog_extension.run({
                "unmapped_concepts": template_unmapped,
                "prioritize_scene_gaps": prioritize_scene_gaps,
                "priority_reason": priority_reason,
            })
            template_suggestions = catalog_ext_result["proposed_new_propositions"]
            template_priority = catalog_ext_result["priority_strategy"]

        template_case_file = kb_output_dir / f"{question_template}_cases.json"
        template_rule_file = kb_output_dir / f"{question_template}_rules.json"
        template_suggestion_file = kb_output_dir / f"{question_template}_catalog_suggestions.json"

        write_json(template_case_file, {
            "split": "train",
            "question_template": question_template,
            "catalog_version": catalog.get("version", ""),
            "num_cases": len(template_cases),
            "cases": template_cases,
        })
        write_json(template_rule_file, {
            "split": "train",
            "question_template": question_template,
            "catalog_version": catalog.get("version", ""),
            "num_rules": len(template_rules),
            "canonical_rules": template_rules,
        })
        write_json(template_suggestion_file, {
            "question_template": question_template,
            "catalog_version": catalog.get("version", ""),
            "num_unmapped_concepts": len(template_unmapped),
            "priority_strategy": template_priority,
            "proposed_new_propositions": template_suggestions,
        })

        avg_t_audit = 0.0
        if template_cases:
            avg_t_audit = sum(c["audit"]["score"] for c in template_cases) / len(template_cases)

        knowledge_bases[question_template] = {
            "num_cases": len(template_cases),
            "num_rules": len(template_rules),
            "num_unmapped_concepts": len(template_unmapped),
            "num_catalog_suggestions": len(template_suggestions),
            "avg_audit_score": avg_t_audit,
            "priority_strategy": template_priority,
            "outputs": {
                "cases": str(template_case_file),
                "rules": str(template_rule_file),
                "catalog_suggestions": str(template_suggestion_file),
            },
        }

    # ---- Final writes ----
    case_payload = {
        "split": "train",
        "catalog_version": catalog.get("version", ""),
        "num_cases": len(case_outputs),
        "cases": case_outputs,
        "knowledge_bases": knowledge_bases,
    }
    rules_payload = {
        "split": "train",
        "catalog_version": catalog.get("version", ""),
        "knowledge_bases": {
            qt: {"num_rules": kb["num_rules"], "rules_file": kb["outputs"]["rules"]}
            for qt, kb in knowledge_bases.items()
        },
    }
    suggestions_payload = {
        "catalog_version": catalog.get("version", ""),
        "knowledge_bases": {
            qt: {
                "num_unmapped_concepts": kb["num_unmapped_concepts"],
                "num_catalog_suggestions": kb["num_catalog_suggestions"],
                "priority_strategy": kb["priority_strategy"],
                "catalog_suggestions_file": kb["outputs"]["catalog_suggestions"],
            }
            for qt, kb in knowledge_bases.items()
        },
    }

    catalog_counts = count_catalog_types(catalog)
    catalog_limits = get_catalog_type_limits(catalog)
    summary_payload = {
        "input_file": args.train_input,
        "catalog_file": args.catalog,
        "runtime_catalog_output": args.runtime_catalog_output,
        "model": args.model,
        "requested_num_samples": sample_limit,
        "requested_dataset_size": requested_dataset_size,
        "processed_this_run": total_samples,
        "skipped_processed_samples": skipped_processed_samples,
        "skipped_content_filter_samples": skipped_content_filter_samples,
        "skipped_samples_file": args.skipped_samples_file,
        "dynamic_expansion_mode": "real_time_with_llm_gate",
        "enable_audit": args.enable_audit,
        "checkpoint_every": args.checkpoint_every,
        "scene_gap_priority_threshold": args.scene_gap_priority_threshold,
        "num_cases": len(case_outputs),
        "num_unmapped_concepts": len(all_unmapped),
        "avg_audit_score": avg_audit,
        "catalog_stats": {
            "final_counts": catalog_counts,
            "limits": catalog_limits,
            "num_dynamic_expansions": len(catalog_update_log),
            "total_accepted_new": sum(len(e["accepted"]) for e in catalog_update_log),
            "expansion_log": catalog_update_log,
        },
        "knowledge_bases": knowledge_bases,
        "outputs": {
            "cases": args.case_output,
            "rules": args.rules_output,
            "catalog_suggestions": args.catalog_suggestions_output,
            "knowledge_base_dir": str(kb_output_dir),
            "runtime_catalog": args.runtime_catalog_output,
            "skipped_samples": args.skipped_samples_file,
        },
    }

    write_json(runtime_catalog_path, catalog)
    write_json(Path(args.case_output), case_payload)
    write_json(Path(args.rules_output), rules_payload)
    write_json(Path(args.catalog_suggestions_output), suggestions_payload)
    write_json(Path(args.summary_output), summary_payload)
    save_processed_ids(Path(args.processed_ids_file), sorted(processed_id_set))
    save_skipped_samples(Path(args.skipped_samples_file), list(skipped_sample_map.values()))

    print("Done.")
    print(json.dumps(summary_payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

