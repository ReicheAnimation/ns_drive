import json
from typing import Any, Dict, List

from driving_knowledge_pipeline.core.common import catalog_type_map
from driving_knowledge_pipeline.core.llm_client import OpenAIJsonClient
from driving_knowledge_pipeline.skills.base import BaseSkill


class ChainFormalizerSkill(BaseSkill):
    name = "chain-formalizer"

    def __init__(self, llm_client: OpenAIJsonClient, catalog: Dict[str, Any]) -> None:
        self.llm_client = llm_client
        self.catalog = catalog
        self.catalog_types = catalog_type_map(catalog)

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sample = payload["normalized_sample"]
        propositions = payload["propositions"]
        decision_proposition = payload["decision_proposition"]

        system_prompt = (
            "You formalize autonomous-driving reasoning into chain-style rules. "
            "Return strict JSON only."
        )
        user_prompt = f"""
Task:
Create one or more if-via-then chains from the sample.

Sample:
{json.dumps(sample, ensure_ascii=False)}

Available propositions:
{json.dumps({"propositions": propositions, "decision_proposition": decision_proposition}, ensure_ascii=False)}

Catalog:
{json.dumps(self.catalog, ensure_ascii=False)}

Output JSON:
{{
  "chains": [
    {{
      "if": ["scene proposition names only"],
      "via": ["bridge proposition names"],
      "then": "decision proposition name",
      "explanation": "short chain explanation"
    }}
  ]
}}

Rules:
- Use only proposition names already present in the available propositions or decision proposition.
- "if" must contain only scene propositions derived from environment observation.
- Subjective risk or action-evaluation propositions must NOT appear in "if"; place them in "via".
- "then" must be the provided decision proposition name.
- "via" should contain bridge propositions when they are useful.
- Keep 1-3 chains per sample.
""".strip()
        response = self.llm_client.complete_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

        available_names = {prop["name"] for prop in propositions if isinstance(prop, dict) and "name" in prop}
        if decision_proposition.get("name"):
            available_names.add(decision_proposition["name"])

        cleaned: List[Dict[str, Any]] = []
        for chain in response.get("chains", []):
            if not isinstance(chain, dict):
                continue
            chain_if = chain.get("if", [])
            chain_via = chain.get("via", [])
            chain_then = chain.get("then", "")
            explanation = chain.get("explanation", "")
            if not isinstance(chain_if, list) or not isinstance(chain_via, list):
                continue
            if not isinstance(chain_then, str) or not isinstance(explanation, str):
                continue

            clean_if = [
                name for name in chain_if
                if isinstance(name, str)
                and name in available_names
                and self.catalog_types.get(name) == "scene"
            ]
            clean_via = [
                name for name in chain_via
                if isinstance(name, str)
                and name in available_names
                and self.catalog_types.get(name) == "bridge"
            ]
            if (
                chain_then != decision_proposition.get("name")
                or self.catalog_types.get(chain_then) != "decision"
                or not clean_if
            ):
                continue

            cleaned.append(
                {
                    "if": sorted(set(clean_if)),
                    "via": sorted(set(clean_via)),
                    "then": chain_then,
                    "explanation": explanation.strip(),
                }
            )

        return {"chains": cleaned}
