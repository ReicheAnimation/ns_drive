import json
import os
import re
import time
from typing import Any, Dict, List




def _extract_json_text(raw_text: str) -> str:
    raw_text = raw_text.strip()
    if not raw_text:
        return "{}"

    try:
        json.loads(raw_text)
        return raw_text
    except Exception:
        pass

    fenced_match = re.search(r"```json\s*(\{.*?\})\s*```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if fenced_match:
        return fenced_match.group(1)

    brace_match = re.search(r"(\{.*\})", raw_text, flags=re.DOTALL)
    if brace_match:
        return brace_match.group(1)

    return "{}"


class OpenAIJsonClient:
    def __init__(
        self,
        model: str,
        retry_count: int = 3,
        retry_sleep_sec: float = 1.5,
        max_tokens: int = 4096,
    ) -> None:
        self.model = model
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        base_url = os.environ.get("OPENAI_BASE_URL", "").strip()
        if not api_key or not base_url:
            raise RuntimeError("Set OPENAI_API_KEY and OPENAI_BASE_URL in the environment")
        from openai import OpenAI
        self.retry_count = retry_count
        self.retry_sleep_sec = retry_sleep_sec
        self.max_tokens = max_tokens
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def complete_json(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        openai_messages: List[Dict[str, str]] = []
        for message in messages:
            role = message.get("role", "")
            content = message.get("content", "")
            if role not in {"system", "user", "assistant"}:
                continue
            openai_messages.append({"role": role, "content": content})

        for attempt in range(self.retry_count):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=openai_messages,
                    temperature=0,
                    max_tokens=self.max_tokens,
                )
                content = (response.choices[0].message.content or "").strip()
                if not content:
                    raise ValueError("API returned empty text content")
                return json.loads(_extract_json_text(content))
            except Exception:
                if attempt == self.retry_count - 1:
                    raise RuntimeError("Model request failed; check provider settings") from None
                time.sleep(self.retry_sleep_sec * (attempt + 1))
        return {}
