import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def detect_question_template(question: str) -> str:
    q = normalize_question(question)
    if q.startswith("What behavior is least likely to cause a traffic incident?"):
        return "least_likely_incident"
    if q.startswith("What is the safest action for the ego vehicle to take in any given situation?"):
        return "safest_action"
    if q.startswith("What is the best way to avoid a collision?"):
        return "avoid_collision"
    return "unknown"


def parse_train_answer(answer: str) -> Tuple[str, str]:
    match = re.search(r"\*\*Final Answer\*\*\s*:\s*(.*)$", answer, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return answer.strip(), ""
    reasoning = answer[: match.start()].strip()
    final_answer = match.group(1).strip()
    return reasoning, final_answer


def build_unified_sample(item: Dict[str, Any], split: str = "train") -> Dict[str, Any]:
    question = item.get("question", "")
    sample_id = item.get("idx", "")

    if split == "train":
        answer = item.get("answer", "")
        reasoning_text, final_answer = parse_train_answer(answer) if isinstance(answer, str) else ("", "")
    else:
        reasoning_text = item.get("steps", "")
        final_answer = item.get("final_answer", "")

    if not isinstance(reasoning_text, str):
        reasoning_text = ""
    if not isinstance(final_answer, str):
        final_answer = ""

    return {
        "sample_id": sample_id,
        "split": split,
        "question": question,
        "question_template": detect_question_template(question),
        "reasoning_text": reasoning_text.strip(),
        "final_answer_text": final_answer.strip(),
    }


def read_dataset(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a JSON array.")
    return data


def load_catalog(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        catalog = json.load(f)
    if not isinstance(catalog, dict):
        raise ValueError(f"{path} is not a valid catalog JSON object.")
    return catalog


def catalog_name_set(catalog: Dict[str, Any]) -> set:
    propositions = catalog.get("propositions", [])
    return {item["name"] for item in propositions if isinstance(item, dict) and "name" in item}


def catalog_type_map(catalog: Dict[str, Any]) -> Dict[str, str]:
    propositions = catalog.get("propositions", [])
    return {
        item["name"]: item.get("type", "")
        for item in propositions
        if isinstance(item, dict) and "name" in item
    }


def count_catalog_types(catalog: Dict[str, Any]) -> Dict[str, int]:
    type_map = catalog_type_map(catalog)
    counts: Dict[str, int] = {}
    for _, t in type_map.items():
        counts[t] = counts.get(t, 0) + 1
    return counts


def get_catalog_type_limits(catalog: Dict[str, Any]) -> Dict[str, int]:
    defaults = {"scene": 64, "ego": 8, "bridge": 64}
    raw = catalog.get("type_limits", {})
    if not isinstance(raw, dict):
        return dict(defaults)
    for k, v in raw.items():
        if isinstance(v, int) and v > 0:
            defaults[k] = v
    return defaults


def apply_new_propositions(
    catalog: Dict[str, Any],
    proposed_new: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    counts = count_catalog_types(catalog)
    limits = get_catalog_type_limits(catalog)
    existing_names = {
        p.get("name", "") for p in catalog.get("propositions", []) if isinstance(p, dict)
    }

    expandable_types = {"scene", "ego", "bridge"}
    for prop in proposed_new:
        name = prop.get("name", "")
        prop_type = prop.get("type", "")
        definition = prop.get("definition", "")
        if (
            not isinstance(name, str)
            or not isinstance(prop_type, str)
            or not isinstance(definition, str)
            or not name.strip()
            or prop_type not in expandable_types
        ):
            rejected.append({"proposal": prop, "reason": f"Invalid format or type '{prop_type}' not expandable."})
            continue
        if name in existing_names:
            rejected.append({"proposal": prop, "reason": "Proposition name already exists in catalog."})
            continue
        limit = limits.get(prop_type)
        current = counts.get(prop_type, 0)
        if limit is not None and current >= limit:
            rejected.append({"proposal": prop, "reason": f"{prop_type} limit reached ({limit})."})
            continue

        catalog.setdefault("propositions", []).append(
            {"name": name, "type": prop_type, "definition": definition}
        )
        existing_names.add(name)
        accepted.append(prop)
        counts[prop_type] = current + 1

    return accepted, rejected


def build_decision_from_final_answer(final_answer_text: str) -> Dict[str, str]:
    text = final_answer_text.lower()
    if "complete stop" in text or "come to a complete stop" in text:
        return {"name": "choose_stop", "explanation": "Mapped from final answer option indicating complete stop."}
    if "brake" in text:
        return {"name": "choose_brake", "explanation": "Mapped from final answer option indicating brake."}
    if "speed up" in text or "accelerat" in text:
        return {"name": "choose_speed_up", "explanation": "Mapped from final answer option indicating acceleration."}
    if "change lane to left" in text or "move left" in text:
        return {"name": "choose_change_lane_left", "explanation": "Mapped from final answer indicating left lane change."}
    if "change lane to right" in text or "move right" in text:
        return {"name": "choose_change_lane_right", "explanation": "Mapped from final answer indicating right lane change."}
    if "maintain speed" in text or "maintain the current speed" in text:
        return {"name": "choose_maintain_speed", "explanation": "Mapped from final answer option indicating maintain speed."}
    if "slow down and assess" in text or "slow down" in text:
        return {"name": "choose_slow_down_assess", "explanation": "Mapped from final answer indicating slow down and assess."}
    if "none of the options" in text:
        return {"name": "choose_none", "explanation": "Mapped from final answer option indicating no suitable option."}
    return {"name": "", "explanation": "Could not deterministically map final answer to decision proposition."}


def build_chain_from_props(
    propositions: List[Dict[str, Any]],
    decision_name: str,
    type_map: Dict[str, str],
) -> List[Dict[str, Any]]:
    if not decision_name:
        return []
    antecedent_types = {"scene", "ego"}
    scene_if = sorted(
        {
            p["name"]
            for p in propositions
            if isinstance(p, dict)
            and isinstance(p.get("name", ""), str)
            and type_map.get(p["name"]) in antecedent_types
        }
    )
    bridge_via = sorted(
        {
            p["name"]
            for p in propositions
            if isinstance(p, dict)
            and isinstance(p.get("name", ""), str)
            and type_map.get(p["name"]) == "bridge"
        }
    )
    if not scene_if:
        return []
    return [
        {
            "if": scene_if,
            "via": bridge_via,
            "then": decision_name,
            "explanation": "Deterministic chain: scene/ego antecedents, bridge intermediaries, decision consequent.",
        }
    ]


def chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]
