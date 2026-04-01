import json
from typing import Any, Dict, List

from driving_knowledge_pipeline.core.llm_client import OpenAIJsonClient
from driving_knowledge_pipeline.skills.base import BaseSkill


class QualityAuditorSkill(BaseSkill):
    name = "quality-auditor"

    def __init__(self, llm_client: OpenAIJsonClient) -> None:
        self.llm_client = llm_client

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        sample = payload["normalized_sample"]
        propositions = payload["propositions"]
        decision_proposition = payload["decision_proposition"]
        chains = payload["chains"]

        system_prompt = (
            "You audit the quality of structured autonomous-driving knowledge extracted from reasoning text. "
            "Return strict JSON only."
        )
        user_prompt = f"""
Task:
Audit the extracted propositions and chains for quality.

Sample:
{json.dumps(sample, ensure_ascii=False)}

Extracted knowledge:
{json.dumps({
    "propositions": propositions,
    "decision_proposition": decision_proposition,
    "chains": chains,
}, ensure_ascii=False)}

Output JSON:
{{
  "score": 0.0,
  "issues": [
    {{
      "type": "missing_evidence|weak_mapping|missing_bridge|decision_mismatch|non_scene_antecedent|other",
      "message": "short issue description"
    }}
  ],
  "summary": "short audit summary"
}}

Rules:
- Score must be between 0 and 1.
- If the output is strong, issues may be an empty list.
- Focus on evidence alignment, proposition quality, and chain completeness.
- Final decision rules must use scene propositions in "if" and bridge propositions in "via".
""".strip()
        response = self.llm_client.complete_json(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
        )
        issues = response.get("issues", [])
        if not isinstance(issues, list):
            issues = []
        cleaned_issues: List[Dict[str, str]] = []
        for issue in issues:
            if not isinstance(issue, dict):
                continue
            issue_type = issue.get("type", "")
            message = issue.get("message", "")
            if isinstance(issue_type, str) and isinstance(message, str) and message.strip():
                cleaned_issues.append({"type": issue_type.strip(), "message": message.strip()})

        score = response.get("score", 0.0)
        if not isinstance(score, (int, float)):
            score = 0.0
        summary = response.get("summary", "")
        if not isinstance(summary, str):
            summary = ""

        return {
            "audit": {
                "score": max(0.0, min(1.0, float(score))),
                "issues": cleaned_issues,
                "summary": summary.strip(),
            }
        }
