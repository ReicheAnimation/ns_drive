import json
from typing import Any, Dict, List

from driving_knowledge_pipeline.core.common import get_catalog_prompt_summary
from driving_knowledge_pipeline.core.llm_client import OpenAIJsonClient
from driving_knowledge_pipeline.skills.base import BaseSkill


class CatalogGateSkill(BaseSkill):
    """LLM-based validator that decides whether each proposed new proposition
    is reasonable and non-redundant before it gets injected into the catalog."""

    name = "catalog-gate"

    def __init__(self, llm_client: OpenAIJsonClient, catalog: Dict[str, Any]) -> None:
        self.llm_client = llm_client
        self.catalog = catalog
        self._catalog_summary_json: str = json.dumps(
            get_catalog_prompt_summary(catalog), ensure_ascii=False
        )

    def refresh_catalog(self, catalog: Dict[str, Any]) -> None:
        self.catalog = catalog
        self._catalog_summary_json = json.dumps(
            get_catalog_prompt_summary(catalog), ensure_ascii=False
        )

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        proposals = payload.get("proposals", [])
        if not proposals:
            return {"accepted": [], "rejected": []}

        system_prompt = (
            "You are a driving-knowledge ontology reviewer. "
            "For each proposed proposition, decide whether it is reasonable, "
            "non-redundant with the existing catalog, and well-defined. "
            "Return strict JSON only."
        )
        catalog_summary = self._catalog_summary_json
        proposals_json = json.dumps(proposals, ensure_ascii=False)
        user_prompt = f"""
Task:
Review each proposed new proposition and decide accept or reject.

Existing catalog:
{catalog_summary}

Proposed propositions:
{proposals_json}

Output JSON:
{{
  "decisions": [
    {{
      "name": "the proposed proposition name",
      "verdict": "accept|reject",
      "reason": "brief justification"
    }}
  ]
}}

Rules:
- Accept if the proposition captures a genuinely new, reusable driving concept not already covered by the catalog.
- Reject if it is redundant with an existing proposition (same semantic even if different name).
- Reject if the definition is too vague or too specific to a single scenario.
- Reject if the type is wrong (e.g. an ego-state labeled as scene, or a subjective judgment labeled as ego).
- ego type: observable states of the ego vehicle (speed, acceleration, heading, etc.). Must be factual, not judgmental.
- scene type: observable states of the external environment (other vehicles, obstacles, lanes, traffic).
- bridge type: intermediate subjective assessments or risk judgments derived from observations.
- Prefer accepting ego propositions that represent discretized, reusable state ranges.
""".strip()

        response = self.llm_client.complete_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )

        decisions = response.get("decisions", [])
        if not isinstance(decisions, list):
            decisions = []

        proposal_map = {p["name"]: p for p in proposals if isinstance(p, dict) and "name" in p}
        accepted: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []

        for dec in decisions:
            if not isinstance(dec, dict):
                continue
            name = dec.get("name", "")
            verdict = dec.get("verdict", "").lower().strip()
            reason = dec.get("reason", "")
            if name not in proposal_map:
                continue
            prop = proposal_map.pop(name)
            if verdict == "accept":
                accepted.append({**prop, "gate_reason": reason})
            else:
                rejected.append({"proposal": prop, "reason": reason})

        for name, prop in proposal_map.items():
            rejected.append({"proposal": prop, "reason": "Not reviewed by gate (missing from LLM output)."})

        return {"accepted": accepted, "rejected": rejected}
