"""PropositionDataset + collate for HuggingFace Trainer (native VLM NCP).

Next Concept Prediction is trained as causal language modeling:
- input_ids: prompt (with visual placeholders) + concept sequence
- labels:    -100 on prompt tokens; concept token ids on target span
"""
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import torch
from PIL import Image, ImageFile
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

CONCEPT_PAD_ID = -100  # CrossEntropy ignore_index


class PropositionDataset(Dataset):
    """
    Each sample:
        - multi-view driving images → preprocessed via Qwen image processor
        - ego_state  (speed, steering, accel, yaw)
        - question_template_id
        - input_ids / labels (causal LM NCP target)
    """

    def __init__(
        self,
        data_file: str,
        image_root: str,
        processor: Any,
        num_props: int,
        data_records: Optional[List[Dict[str, Any]]] = None,
        ego_state_file: Optional[str] = None,
        skip_invalid_samples: bool = True,
        per_view_width: int = 384,
        per_view_height: int = 216,
        prompt_max_length: int = 64,
        prompt_concept_examples_k: int = 64,
        selected_global_prop_ids: Optional[List[int]] = None,
        template_selected_global_prop_ids: Optional[Dict[str, List[int]]] = None,
        local_prop_id_to_name: Optional[Dict[int, str]] = None,
        concept_token_ids: Optional[Dict[int, int]] = None,
        concept_bos_token_id: Optional[int] = None,
        concept_eos_token_id: Optional[int] = None,
        text_pad_token_id: int = 0,
    ):
        if data_records is not None:
            if not isinstance(data_records, list):
                raise ValueError("data_records must be a list of samples.")
            self.samples = data_records
        else:
            with open(data_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or not isinstance(data.get("samples"), list):
                raise ValueError(f"Invalid data format in {data_file}: expected {{'samples': [...]}}")
            self.samples = data["samples"]
        self.num_props = num_props
        self.image_root = Path(image_root)
        self.processor = processor
        self.skip_invalid_samples = skip_invalid_samples
        self.per_view_width = max(16, int(per_view_width))
        self.per_view_height = max(16, int(per_view_height))
        self.prompt_max_length = prompt_max_length
        self.prompt_concept_examples_k = max(0, int(prompt_concept_examples_k))
        self.selected_global_prop_ids = selected_global_prop_ids or list(range(num_props))
        self.template_selected_global_prop_ids = template_selected_global_prop_ids or {}
        self.local_prop_id_to_name = local_prop_id_to_name or {}
        self.concept_token_ids = concept_token_ids or {}
        self.concept_bos_token_id = concept_bos_token_id
        self.concept_eos_token_id = concept_eos_token_id
        self.text_pad_token_id = int(text_pad_token_id)
        if self.concept_bos_token_id is None or self.concept_eos_token_id is None:
            raise ValueError("concept_bos_token_id / concept_eos_token_id are required.")
        self.global_to_local_prop_id = {
            int(gid): idx for idx, gid in enumerate(self.selected_global_prop_ids)
        }
        self.template_selected_local_prop_ids: Dict[str, Set[int]] = {}
        for tpl, gids in self.template_selected_global_prop_ids.items():
            local_ids = {
                self.global_to_local_prop_id[gid]
                for gid in gids
                if gid in self.global_to_local_prop_id
            }
            self.template_selected_local_prop_ids[str(tpl)] = local_ids

        if self.processor is None:
            raise ValueError("processor is None. Check the qwen model path and processor loading.")
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        if self.tokenizer is None:
            raise ValueError("processor.tokenizer is required for text-target supervision.")
        if not str(self.image_root).strip():
            raise ValueError("image_root is empty. Please set --image_root to nuScenes data root.")
        if not self.image_root.exists():
            raise FileNotFoundError(f"image_root does not exist: {self.image_root}")

        self.ego_states: Dict[str, Dict[str, float]] = {}
        if ego_state_file and Path(ego_state_file).exists():
            with open(ego_state_file, "r", encoding="utf-8") as f:
                self.ego_states = json.load(f)

        if self.skip_invalid_samples:
            self.samples = self._filter_valid_samples(self.samples)

    def _resolve_image_path(self, img_path: str) -> Path:
        p = Path(img_path)
        if p.is_absolute():
            return p
        return self.image_root / p

    def _filter_valid_samples(self, samples: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        filtered: List[Dict[str, Any]] = []
        skipped = 0
        for sample in samples:
            if not isinstance(sample, dict):
                skipped += 1
                continue
            image_list = sample.get("images", sample.get("image", []))
            if not isinstance(image_list, list) or len(image_list) == 0:
                skipped += 1
                continue
            if any(not self._resolve_image_path(str(p)).exists() for p in image_list):
                skipped += 1
                continue
            filtered.append(sample)
        if skipped > 0:
            print(f"[Dataset] Skipped {skipped} invalid samples; kept {len(filtered)}.")
        return filtered

    def __len__(self) -> int:
        return len(self.samples)

    def get_selected_target_prop_ids(self, sample: Dict[str, Any]) -> List[int]:
        selected: List[int] = []
        template = str(sample.get("question_template", ""))
        allowed = self.template_selected_global_prop_ids.get(template, None)
        for pid in sample.get("target_prop_ids", []):
            if not isinstance(pid, int):
                continue
            if pid not in self.global_to_local_prop_id:
                continue
            if allowed is not None and pid not in allowed:
                continue
            selected.append(self.global_to_local_prop_id[pid])
        return selected

    def get_active_local_prop_ids(self, sample: Dict[str, Any]) -> List[int]:
        template = str(sample.get("question_template", ""))
        allowed_local = self.template_selected_local_prop_ids.get(template, None)
        if allowed_local is None:
            return list(range(self.num_props))
        return sorted(list(allowed_local))

    @staticmethod
    def _knowledge_type_text(question_template: str) -> str:
        mapping = {
            "avoid_collision": "avoid collision",
            "least_likely_incident": "minimize incident likelihood",
            "safest_action": "maximize overall driving safety",
        }
        return mapping.get(question_template, question_template.replace("_", " "))

    def _build_prompt(self, sample: Dict[str, Any], num_images: int) -> str:
        image_list = sample.get("images", sample.get("image", []))
        if not isinstance(image_list, list):
            image_list = []

        def _camera_tag(path_str: str) -> str:
            m = re.search(r"__(CAM_[A-Z_]+)__", str(path_str))
            if m:
                return m.group(1)
            name = Path(str(path_str)).name.upper()
            m2 = re.search(r"(CAM_[A-Z_]+)", name)
            return m2.group(1) if m2 else "UNKNOWN_CAMERA"

        cam_tags = [_camera_tag(p) for p in image_list]
        order_lines = []
        for i, cam in enumerate(cam_tags, start=1):
            order_lines.append(f"{i}) {cam}")
        if order_lines:
            row_hint = (
                "Top row is images 1-3; bottom row is images 4-6 "
                "(if six camera views are provided)."
            )
            order_hint = (
                "Image order:\n" + "\n".join(order_lines) + "\n" + row_hint + "\n"
            )
        else:
            order_hint = ""

        custom_prompt_text = str(sample.get("custom_prompt_text", "")).strip()
        if custom_prompt_text:
            vision_slots = "".join(
                "<|vision_start|><|image_pad|><|vision_end|>\n" for _ in range(max(1, num_images))
            )
            return f"{vision_slots}{order_hint}{custom_prompt_text}"

        knowledge_type = self._knowledge_type_text(str(sample.get("question_template", "safe driving")))
        vision_slots = "".join(
            "<|vision_start|><|image_pad|><|vision_end|>\n" for _ in range(max(1, num_images))
        )
        active_local_ids = self.get_active_local_prop_ids(sample)
        concept_examples: List[str] = []
        for lid in active_local_ids:
            name = self.local_prop_id_to_name.get(int(lid), f"concept_{int(lid)}")
            name = str(name).replace("\n", " ").strip()
            concept_examples.append(name)
            if len(concept_examples) >= self.prompt_concept_examples_k:
                break
        concept_hint = ""
        if concept_examples:
            concept_hint = (
                "\nOptional concept examples (select only truly relevant ones): "
                + ", ".join(concept_examples)
                + "."
            )
        return (
            f"{vision_slots}"
            f"{order_hint}"
            "You are an autonomous driving safety expert. "
            "Based on the visual scene, identify which environmental information "
            f"should be prioritized in order to {knowledge_type}. "
            "Output format requirement: first provide step-by-step reasoning in plain text, "
            "then output <concept_bos> followed by relevant concept tokens and end with <concept_eos>."
            f"{concept_hint}"
        )

    def _build_target_concept_token_ids(self, sample: Dict[str, Any]) -> List[int]:
        # Canonical order for NCP: sorted local proposition ids.
        local_ids = sorted(self.get_selected_target_prop_ids(sample))
        out: List[int] = []
        for lid in local_ids:
            if lid not in self.concept_token_ids:
                raise KeyError(f"Missing concept token id for local prop id {lid}")
            out.append(int(self.concept_token_ids[lid]))
        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]

        images: List[Image.Image] = []
        image_list = sample.get("images", sample.get("image", []))
        if not isinstance(image_list, list) or len(image_list) == 0:
            raise ValueError(f"Sample has no images: sample_id={sample.get('sample_id', 'unknown')}")
        for img_path in image_list:
            full_path = self._resolve_image_path(str(img_path))
            if not full_path.exists():
                raise FileNotFoundError(f"Missing image for sample {sample.get('sample_id', 'unknown')}: {full_path}")
            with Image.open(full_path) as img:
                rgb = img.convert("RGB")
                # Keep multi-image semantics while capping visual token count.
                rgb = rgb.resize((self.per_view_width, self.per_view_height), resample=Image.BICUBIC)
                images.append(rgb)

        prompt = self._build_prompt(sample, num_images=len(images))
        proc_kwargs: Dict[str, Any] = dict(
            text=[prompt],
            images=images,
            return_tensors="pt",
            truncation=False,
            padding=False,
            return_mm_token_type_ids=True,
        )
        try:
            processed = self.processor(**proc_kwargs)
        except Exception:
            # Some processor versions expect batched multi-image as nested list.
            proc_kwargs["images"] = [images]
            try:
                processed = self.processor(**proc_kwargs)
            except TypeError:
                proc_kwargs.pop("return_mm_token_type_ids", None)
                processed = self.processor(**proc_kwargs)
        if (
            "pixel_values" not in processed
            or "image_grid_thw" not in processed
            or "input_ids" not in processed
            or "attention_mask" not in processed
        ):
            raise KeyError(
                "processor output missing required keys: "
                "input_ids/attention_mask/pixel_values/image_grid_thw"
            )
        pixel_values: torch.Tensor = processed["pixel_values"]
        image_grid_thw: torch.Tensor = processed["image_grid_thw"]
        prompt_input_ids = processed["input_ids"].squeeze(0).to(torch.long)
        prompt_attention_mask = processed["attention_mask"].squeeze(0).to(torch.long)
        mm_token_type_ids = processed.get("mm_token_type_ids", None)
        if mm_token_type_ids is None:
            raise ValueError(
                "processor 未返回 mm_token_type_ids。请使用 Qwen2-VL/2.5-VL 的 AutoProcessor，"
                "并设置 return_mm_token_type_ids=True；不要用全 0 代替（会破坏 M-RoPE）。"
            )
        mm_token_type_ids = mm_token_type_ids.squeeze(0).to(torch.long)

        ego_ext = self.ego_states.get(sample["sample_id"], {})
        ego_state = torch.tensor(
            [
                ego_ext.get("speed", sample.get("ego_speed", 0.0)),
                ego_ext.get("steering_angle", 0.0),
                ego_ext.get("acceleration", 0.0),
                ego_ext.get("yaw_rate", 0.0),
            ],
            dtype=torch.float32,
        )

        question_id = torch.tensor(sample["question_template_id"], dtype=torch.long)

        # ─── NCP target: [BOS, concepts..., EOS] appended to prompt ───
        concept_tokens = self._build_target_concept_token_ids(sample)
        if concept_tokens:
            target_input = torch.tensor(
                [self.concept_bos_token_id] + concept_tokens + [self.concept_eos_token_id],
                dtype=torch.long,
            )
            # Bug 4 fix: supervise <concept_bos> too. Without it the model is
            # never asked to predict BOS after the reasoning segment, so at
            # generation time it never emits the boundary token and stage 2
            # has to fall back to manually injecting BOS.
            target_labels = torch.tensor(
                [self.concept_bos_token_id] + concept_tokens + [self.concept_eos_token_id],
                dtype=torch.long,
            )
        else:
            target_input = torch.empty(0, dtype=torch.long)
            target_labels = torch.empty(0, dtype=torch.long)
        target_text = str(sample.get("target_reasoning_text", "")).strip()
        if target_text:
            text_tok_ids = self.tokenizer.encode(target_text, add_special_tokens=False)
            if text_tok_ids:
                text_tok = torch.tensor(text_tok_ids, dtype=torch.long)
                target_input = torch.cat([text_tok, target_input], dim=0)
                target_labels = torch.cat([text_tok.clone(), target_labels], dim=0)
        input_ids = torch.cat([prompt_input_ids, target_input], dim=0)
        attention_mask = torch.cat(
            [prompt_attention_mask, torch.ones_like(target_input)], dim=0
        )
        # concept tokens are plain text tokens in multimodal type ids.
        mm_token_type_ids = torch.cat(
            [mm_token_type_ids, torch.zeros_like(target_input)], dim=0
        )
        labels = torch.full_like(input_ids, fill_value=CONCEPT_PAD_ID)
        tgt_start = int(prompt_input_ids.shape[0])
        labels[tgt_start:] = target_labels

        # multi-hot labels kept for evaluation convenience
        labels_multihot = torch.zeros(self.num_props, dtype=torch.float32)
        for lid in sorted(self.get_selected_target_prop_ids(sample)):
            if 0 <= lid < self.num_props:
                labels_multihot[lid] = 1.0

        return {
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
            "ego_state": ego_state,
            "question_id": question_id,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "labels": labels,
            "labels_multihot": labels_multihot,
            "text_pad_token_id": torch.tensor(self.text_pad_token_id, dtype=torch.long),
            "prompt_length": torch.tensor(tgt_start, dtype=torch.long),
            "n_views": torch.tensor(image_grid_thw.shape[0], dtype=torch.long),
        }


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """All outputs are tensors - robust with .get() fallbacks."""
    _t0 = torch.tensor(0)
    pad_token_id = int(batch[0].get("text_pad_token_id", _t0).item()) or 0
    input_ids = pad_sequence([b["input_ids"] for b in batch], batch_first=True, padding_value=pad_token_id)
    attention_mask = pad_sequence([b["attention_mask"] for b in batch], batch_first=True, padding_value=0)
    mm_token_type_ids = pad_sequence([b["mm_token_type_ids"] for b in batch], batch_first=True, padding_value=0)
    labels = pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=CONCEPT_PAD_ID)
    return {
        "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0),
        "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0),
        "ego_state": torch.stack([b["ego_state"] for b in batch]),
        "question_id": torch.stack([b["question_id"] for b in batch]),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mm_token_type_ids": mm_token_type_ids,
        "labels": labels,
        "labels_multihot": torch.stack([b["labels_multihot"] for b in batch]),
        "prompt_length": torch.stack([b["prompt_length"] for b in batch]),
        "n_views_per_sample": torch.stack([b["n_views"] for b in batch]),
    }

    def _safe_stack(key, dim=0):
        vals = [b[key] for b in batch if key in b]
        if not vals:
            raise KeyError(f"collate_fn: key '{key}' missing from all {len(batch)} samples")
        fn = torch.cat if dim == 0 else torch.stack
        return fn(vals, dim=dim)
    input_ids = pad_sequence(
        [b.get("input_ids", torch.zeros(1, dtype=torch.long)) for b in batch],
        batch_first=True, padding_value=pad_token_id)
    attention_mask = pad_sequence(
        [b.get("attention_mask", torch.ones(1, dtype=torch.long)) for b in batch],
        batch_first=True, padding_value=0)
    mm_token_type_ids = pad_sequence(
        [b.get("mm_token_type_ids", torch.zeros(1, dtype=torch.long)) for b in batch],
        batch_first=True, padding_value=0)
    labels = pad_sequence(
        [b.get("labels", torch.full((1,), fill_value=-100, dtype=torch.long)) for b in batch],
        batch_first=True, padding_value=-100)
    return {
        "pixel_values": torch.cat([b["pixel_values"] for b in batch], dim=0),
        "image_grid_thw": torch.cat([b["image_grid_thw"] for b in batch], dim=0),
        "ego_state": torch.stack([b["ego_state"] for b in batch]),
        "question_id": torch.stack([b["question_id"] for b in batch]),
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "mm_token_type_ids": mm_token_type_ids,
        "labels": labels,
        "labels_multihot": torch.stack([b["labels_multihot"] for b in batch]),
        "prompt_length": torch.stack([b["prompt_length"] for b in batch]),
        "n_views_per_sample": torch.stack([b["n_views"] for b in batch]),
    }
