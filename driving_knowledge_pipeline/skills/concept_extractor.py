import json
from typing import Any, Dict, List

from driving_knowledge_pipeline.core.llm_client import OpenAIJsonClient
from driving_knowledge_pipeline.skills.base import BaseSkill


class DrivingConceptExtractorSkill(BaseSkill):
    name = "concept-extractor"

    def __init__(self, llm_client: OpenAIJsonClient) -> None:
        self.llm_client = llm_client

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sample = payload["normalized_sample"]
        system_prompt = (
            "You are a driving concept extractor. "
            "Read reasoning text and extract reusable, safety-relevant driving concepts. "
            "Return strict JSON only."
        )
        user_prompt = f"""
Task:
Extract candidate driving concepts from the reasoning chain.

Input:
{json.dumps(sample, ensure_ascii=False)}

Output JSON:
{{
  "concepts": [
    {{
      "phrase": "short text span",
      "normalized_concept": "canonical short concept",
      "concept_type": "object|position|state|ego_status|risk|action_feasibility|decision_hint",
      "explanation": "short explanation"
    }}
  ]
}}

Rules:
- Keep 3-12 concepts when possible.
- Focus on objects, lane state, risk, action feasibility, ego vehicle status, and decision hints.
- IMPORTANT: Actively extract ego vehicle observable states (current speed, acceleration, standstill, heading, etc.) as concept_type "ego_status".
- If the reasoning mentions specific speed values (e.g. "20.96 km/h"), extract them as ego_status concepts.
- Do not include generic phrases like "the situation" or "the image".
- Prefer reusable normalized_concept strings.
""".strip()
        response = self.llm_client.complete_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        concepts = response.get("concepts", [])
        if not isinstance(concepts, list):
            concepts = []

        cleaned: List[Dict[str, Any]] = []
        for concept in concepts:
            if not isinstance(concept, dict):
                continue
            phrase = concept.get("phrase", "")
            normalized = concept.get("normalized_concept", "")
            concept_type = concept.get("concept_type", "")
            explanation = concept.get("explanation", "")
            if not all(isinstance(v, str) for v in [phrase, normalized, concept_type, explanation]):
                continue
            if not normalized.strip():
                continue
            cleaned.append(
                {
                    "phrase": phrase.strip(),
                    "normalized_concept": normalized.strip(),
                    "concept_type": concept_type.strip(),
                    "explanation": explanation.strip(),
                }
            )
        return {"concepts": cleaned}
