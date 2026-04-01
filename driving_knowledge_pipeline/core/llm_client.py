import json
import re
import time
from typing import Any, Dict, List

import anthropic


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


class MiniMaxJsonClient:
    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.minimaxi.com/anthropic",
        retry_count: int = 3,
        retry_sleep_sec: float = 1.5,
        max_tokens: int = 4096,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.retry_count = retry_count
        self.retry_sleep_sec = retry_sleep_sec
        self.max_tokens = max_tokens
        self.client = anthropic.Anthropic(api_key=api_key, base_url=base_url)

    def complete_json(self, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        system_text = ""
        anthropic_messages: List[Dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "")
            content = message.get("content", "")
            if role == "system":
                system_text = content
                continue
            anthropic_messages.append(
                {
                    "role": role,
                    "content": [{"type": "text", "text": content}],
                }
            )

        for attempt in range(self.retry_count):
            try:
                response = self.client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=0,
                    system=system_text,
                    messages=anthropic_messages,
                )
                if response.content is None:
                    raise ValueError("API returned empty content (None)")
                text_blocks = []
                for block in response.content:
                    if getattr(block, "type", "") == "text":
                        text_blocks.append(getattr(block, "text", ""))
                content = "\n".join(text_blocks).strip()
                if not content:
                    raise ValueError("API returned empty text content")
                return json.loads(_extract_json_text(content))
            except Exception:
                if attempt == self.retry_count - 1:
                    raise
                time.sleep(self.retry_sleep_sec * (attempt + 1))
        return {}


OpenAIJsonClient = MiniMaxJsonClient
