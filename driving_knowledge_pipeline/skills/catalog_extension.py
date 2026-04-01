import json
from typing import Any, Dict, List

from driving_knowledge_pipeline.core.llm_client import OpenAIJsonClient
from driving_knowledge_pipeline.skills.base import BaseSkill


class CatalogExtensionRecommenderSkill(BaseSkill):
    name = "catalog-extension-recommender"

    def __init__(self, llm_client: OpenAIJsonClient, catalog: Dict[str, Any]) -> None:
        self.llm_client = llm_client
        self.catalog = catalog

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        unmapped_concepts = payload["unmapped_concepts"]
        if not unmapped_concepts:
            return {
                "proposed_new_propositions": [],
                "priority_strategy": {
                    "applied": False,
                    "reason": "No unmapped concepts.",
                },
            }

        prioritize_scene_gaps = bool(payload.get("prioritize_scene_gaps", False))
        priority_reason = payload.get("priority_reason", "")
        if not isinstance(priority_reason, str):
            priority_reason = ""

        system_prompt = (
            "You recommend controlled proposition catalog extensions for autonomous-driving knowledge extraction. "
            "Return strict JSON only."
        )
        user_prompt = f"""
Task:
Review unmapped concepts and propose a small number of new propositions.

Current catalog:
{json.dumps(self.catalog, ensure_ascii=False)}

Unmapped concepts:
{json.dumps(unmapped_concepts, ensure_ascii=False)}

Output JSON:
{{
  "proposed_new_propositions": [
    {{
      "name": "snake_case proposition name",
      "type": "scene|ego|bridge|decision",
      "definition": "short definition",
      "supporting_concepts": ["concept phrase 1", "concept phrase 2"]
    }}
  ]
}}

Rules:
- Propose at most 10 new propositions.
- Prefer scene, ego, or bridge propositions.
- ego type: factual observable states of the ego vehicle (speed range, acceleration, heading). Max 8 ego propositions.
- Do not repeat concepts already covered by the current catalog.
- New propositions should only be proposed after failing to map concepts to the current catalog.
- If scene-gap priority is enabled, prioritize missing scene propositions before bridge propositions whenever possible.

Scene-gap priority:
{json.dumps({
    "prioritize_scene_gaps": prioritize_scene_gaps,
    "priority_reason": priority_reason,
}, ensure_ascii=False)}
""".strip()
        response = self.llm_client.complete_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        proposals = response.get("proposed_new_propositions", [])
        if not isinstance(proposals, list):
            proposals = []
        cleaned: List[Dict[str, Any]] = []
        for item in proposals:
            if not isinstance(item, dict):
                continue
            name = item.get("name", "")
            prop_type = item.get("type", "")
            definition = item.get("definition", "")
            supporting = item.get("supporting_concepts", [])
            if not all(isinstance(v, str) for v in [name, prop_type, definition]):
                continue
            if not isinstance(supporting, list):
                supporting = []
            cleaned.append(
                {
                    "name": name.strip(),
                    "type": prop_type.strip(),
                    "definition": definition.strip(),
                    "supporting_concepts": [v.strip() for v in supporting if isinstance(v, str) and v.strip()],
                }
            )

        if prioritize_scene_gaps:
            cleaned.sort(key=lambda item: (0 if item.get("type") == "scene" else 1, item.get("name", "")))

        return {
            "proposed_new_propositions": cleaned,
            "priority_strategy": {
                "applied": prioritize_scene_gaps,
                "reason": priority_reason or (
                    "Scene-gap priority enabled due to high unmapped concept volume."
                    if prioritize_scene_gaps
                    else "Standard catalog extension mode."
                ),
            },
        }
