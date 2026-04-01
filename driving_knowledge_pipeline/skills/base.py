from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseSkill(ABC):
    name = "base-skill"

    @abstractmethod
    def run(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError
