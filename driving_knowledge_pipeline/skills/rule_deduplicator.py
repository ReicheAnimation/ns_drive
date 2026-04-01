from collections import defaultdict
from typing import Any, Dict, List, Tuple

from driving_knowledge_pipeline.core.common import catalog_type_map
from driving_knowledge_pipeline.skills.base import BaseSkill


class RuleDeduplicatorSkill(BaseSkill):
    name = "rule-deduplicator"

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        case_outputs = payload["case_outputs"]
        catalog = payload.get("catalog", {})
        type_map = catalog_type_map(catalog) if isinstance(catalog, dict) else {}
        grouped: Dict[Tuple[Tuple[str, ...], Tuple[str, ...], str], List[Dict[str, Any]]] = defaultdict(list)

        antecedent_types = {"scene", "ego"}
        for case in case_outputs:
            sample_id = case.get("sample_id", "")
            for chain in case.get("chains", []):
                chain_if = [
                    name for name in chain.get("if", [])
                    if isinstance(name, str) and type_map.get(name) in antecedent_types
                ]
                chain_via = [
                    name for name in chain.get("via", [])
                    if isinstance(name, str) and type_map.get(name) == "bridge"
                ]
                then_name = chain.get("then", "")
                if not chain_if or (type_map and type_map.get(then_name) != "decision"):
                    continue
                signature = (
                    tuple(sorted(chain_if)),
                    tuple(sorted(chain_via)),
                    then_name,
                )
                grouped[signature].append(
                    {
                        "sample_id": sample_id,
                        "question_template": case.get("question_template", ""),
                        "chain_explanation": chain.get("explanation", ""),
                    }
                )

        canonical_rules: List[Dict[str, Any]] = []
        for index, (signature, support_cases) in enumerate(
            sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0])),
            start=1,
        ):
            if_props, via_props, then_prop = signature
            canonical_rules.append(
                {
                    "rule_id": f"R{index:04d}",
                    "if": list(if_props),
                    "via": list(via_props),
                    "then": then_prop,
                    "support": len(support_cases),
                    "source_samples": [case["sample_id"] for case in support_cases],
                    "source_question_templates": sorted(
                        {case["question_template"] for case in support_cases if case["question_template"]}
                    ),
                }
            )

        return {"canonical_rules": canonical_rules}
