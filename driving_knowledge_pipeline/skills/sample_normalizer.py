from typing import Any, Dict

from driving_knowledge_pipeline.core.common import build_unified_sample
from driving_knowledge_pipeline.skills.base import BaseSkill


class SampleNormalizerSkill(BaseSkill):
    name = "sample-normalizer"

    def __init__(self, split: str = "train") -> None:
        self.split = split

    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        item = payload["item"]
        unified = build_unified_sample(item, split=self.split)
        return {"normalized_sample": unified}
