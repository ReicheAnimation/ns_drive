import json
from typing import Any, Dict, List

from driving_knowledge_pipeline.core.common import (
    catalog_name_set,
    catalog_type_map,
    count_catalog_types,
    get_catalog_prompt_summary,
    get_catalog_type_limits,
)
from driving_knowledge_pipeline.core.llm_client import OpenAIJsonClient
from driving_knowledge_pipeline.skills.base import BaseSkill


class PropositionAttributionSkill(BaseSkill):
    name = "proposition-mapper"

    def __init__(self, llm_client: OpenAIJsonClient, catalog: Dict[str, Any]) -> None:
        self.llm_client = llm_client
        self.catalog = catalog
        self.catalog_names = catalog_name_set(catalog)
        self.catalog_types = catalog_type_map(catalog)
        self._catalog_summary_json: str = json.dumps(
            get_catalog_prompt_summary(catalog), ensure_ascii=False
        )

    def refresh_catalog(self, catalog: Dict[str, Any]) -> None:
        self.catalog = catalog
        self.catalog_names = catalog_name_set(catalog)
        self.catalog_types = catalog_type_map(catalog)
        self._catalog_summary_json = json.dumps(
            get_catalog_prompt_summary(catalog), ensure_ascii=False
        )

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sample = payload["normalized_sample"]
        concepts = payload.get("concepts", [])

        counts = count_catalog_types(self.catalog)
        limits = get_catalog_type_limits(self.catalog)
        scene_info = f"{counts.get('scene', 0)}/{limits.get('scene', 64)}"
        ego_info = f"{counts.get('ego', 0)}/{limits.get('ego', 8)}"
        bridge_info = f"{counts.get('bridge', 0)}/{limits.get('bridge', 64)}"

        system_prompt = (
            "You map candidate driving concepts to a controlled proposition catalog. "
            "The catalog has four types: scene (environment), ego (ego-vehicle observable state), "
            "bridge (intermediate judgment), decision (final action). "
            "Return strict JSON only."
        )
        user_prompt = f"""
Task:
Map the candidate concepts to proposition names in the catalog.
If some concepts cannot be mapped, report them as unmapped and propose new propositions.

Sample:
{json.dumps(sample, ensure_ascii=False)}

Concepts:
{json.dumps({"concepts": concepts}, ensure_ascii=False)}

Catalog:
{self._catalog_summary_json}

Output JSON:
{{
  "propositions": [
    {{
      "name": "catalog proposition name only",
      "explanation": "sample-specific natural language explanation",
      "evidence": "short quote or paraphrase from reasoning",
      "confidence": 0.0
    }}
  ],
  "unmapped_concepts": [
    {{
      "phrase": "source phrase",
      "reason": "why no proposition matches"
    }}
  ],
  "proposed_new_propositions": [
    {{
      "name": "snake_case proposition name",
      "type": "scene|ego|bridge",
      "definition": "short reusable definition",
      "supporting_concepts": ["short concept text 1"],
      "reason": "why existing catalog is insufficient"
    }}
  ]
}}

Rules:
- Use only proposition names from the catalog in "propositions".
- Include scene, ego, AND bridge propositions. Actively look for ego-vehicle states (speed, acceleration, heading).
- Include 2-10 propositions when possible.
- Confidence between 0 and 1.
- If concepts list is empty, infer concepts directly from sample.reasoning_text.
- For unmapped concepts, propose new propositions of the appropriate type:
  * ego: factual ego-vehicle observable states (speed range, acceleration, standstill, etc.)
  * scene: factual external environment observations
  * bridge: subjective risk/feasibility assessments
- NEVER propose new decision propositions.
- Current catalog capacity:
  * scene: {scene_info}
  * ego: {ego_info}
  * bridge: {bridge_info}
- Only propose new propositions if no existing proposition adequately covers the concept.
""".strip()

        response = self.llm_client.complete_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

        cleaned_props: List[Dict[str, Any]] = []
        seen = set()
        for item in response.get("propositions", []):
            if not isinstance(item, dict):
                continue
            name = item.get("name", "")
            if not isinstance(name, str) or name not in self.catalog_names or name in seen:
                continue
            seen.add(name)
            explanation = item.get("explanation", "")
            evidence = item.get("evidence", "")
            confidence = item.get("confidence", 0.0)
            if not isinstance(explanation, str):
                explanation = ""
            if not isinstance(evidence, str):
                evidence = ""
            if not isinstance(confidence, (int, float)):
                confidence = 0.0
            cleaned_props.append(
                {
                    "name": name,
                    "explanation": explanation.strip(),
                    "evidence": evidence.strip(),
                    "confidence": max(0.0, min(1.0, float(confidence))),
                }
            )

        unmapped: List[Dict[str, str]] = []
        for item in response.get("unmapped_concepts", []):
            if not isinstance(item, dict):
                continue
            phrase = item.get("phrase", "")
            reason = item.get("reason", "")
            if isinstance(phrase, str) and isinstance(reason, str) and phrase.strip():
                unmapped.append({"phrase": phrase.strip(), "reason": reason.strip()})

        expandable_types = {"scene", "ego", "bridge"}
        proposed_new: List[Dict[str, Any]] = []
        for item in response.get("proposed_new_propositions", []):
            if not isinstance(item, dict):
                continue
            name = item.get("name", "")
            prop_type = item.get("type", "")
            definition = item.get("definition", "")
            supporting = item.get("supporting_concepts", [])
            reason = item.get("reason", "")
            if not all(isinstance(v, str) for v in [name, prop_type, definition, reason]):
                continue
            if prop_type not in expandable_types:
                continue
            if not isinstance(supporting, list):
                supporting = []
            if not name.strip() or name in self.catalog_names:
                continue
            limit = limits.get(prop_type)
            current = counts.get(prop_type, 0)
            if limit is not None and current >= limit:
                continue
            proposed_new.append(
                {
                    "name": name.strip(),
                    "type": prop_type,
                    "definition": definition.strip(),
                    "supporting_concepts": [
                        v.strip() for v in supporting if isinstance(v, str) and v.strip()
                    ],
                    "reason": reason.strip(),
                }
            )

        return {
            "propositions": cleaned_props,
            "unmapped_concepts": unmapped,
            "proposed_new_propositions": proposed_new,
        }
