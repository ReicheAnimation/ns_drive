import json
from typing import Any, Dict

from driving_knowledge_pipeline.core.common import catalog_name_set, catalog_type_map
from driving_knowledge_pipeline.core.llm_client import OpenAIJsonClient
from driving_knowledge_pipeline.skills.base import BaseSkill


class DecisionGrounderSkill(BaseSkill):
    name = "decision-grounder"

    def __init__(self, llm_client: OpenAIJsonClient, catalog: Dict[str, Any]) -> None:
        self.llm_client = llm_client
        self.catalog = catalog
        self.catalog_names = catalog_name_set(catalog)
        self.catalog_types = catalog_type_map(catalog)

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sample = payload["normalized_sample"]
        system_prompt = (
            "You map the final answer to one controlled decision proposition. "
            "Return strict JSON only."
        )
        user_prompt = f"""
Task:
Ground the final answer into one decision proposition from the catalog.

Sample:
{json.dumps(sample, ensure_ascii=False)}

Catalog:
{json.dumps(self.catalog, ensure_ascii=False)}

Output JSON:
{{
  "decision_proposition": {{
    "name": "one decision proposition name from the catalog",
    "explanation": "why this decision matches the final answer"
  }}
}}

Rules:
- Use exactly one decision proposition.
- The proposition must align with final_answer_text and question_template.
- Do not output non-decision propositions.
""".strip()
        response = self.llm_client.complete_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        decision = response.get("decision_proposition", {})
        if not isinstance(decision, dict):
            decision = {}

        name = decision.get("name", "")
        explanation = decision.get("explanation", "")
        if (
            not isinstance(name, str)
            or name not in self.catalog_names
            or self.catalog_types.get(name) != "decision"
        ):
            name = ""
        if not isinstance(explanation, str):
            explanation = ""

        return {
            "decision_proposition": {
                "name": name,
                "explanation": explanation.strip(),
            }
        }
