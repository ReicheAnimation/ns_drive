"""PropositionDataset v2 — stitched 2×3 panorama + ego speed in prompt.

Differences from v1 (proposition_model/dataset.py):

1. **Visual format**: instead of feeding 6 separate images to Qwen, the 6
   nuScenes camera views are stitched into a single 2×3 panorama image
   (default 3 × 384 wide × 2 × 216 tall = 1152 × 432). Each sub-tile carries
   a small dark label in the top-left ("FRONT_LEFT", "FRONT", ...). This
   matches the visual prior baked into DriveLMM's CoT, which talks about
   "top row" / "bottom row" / "front-left" / "back-right" assuming a
   pre-stitched panorama.

2. **Prompt rewrite**: only one ``<|vision_start|><|image_pad|><|vision_end|>``
   slot. Layout is described in plain English ("top row left → right …").
   Ego speed is appended ("Current ego vehicle speed: XX.XX km/h.")
   matching DriveLMM-style mentions like *"current speed of 20.96 km/h"*.

3. **Canonical release format**: this is the dataset implementation used by
   the released training and evaluation entry points. ``dataset.py`` remains
   only as the shared base class and collator implementation.

Tile order in the panorama:

    ┌──────────┬──────────┬──────────┐
    │ FRONT_LEFT │ FRONT      │ FRONT_RIGHT │
    ├──────────┼──────────┼──────────┤
    │ BACK_LEFT  │ BACK       │ BACK_RIGHT  │
    └──────────┴──────────┴──────────┘
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFile, ImageFont

from proposition_model.dataset import (
    CONCEPT_PAD_ID,
    PropositionDataset,
    collate_fn,  # re-exported for callers
)

ImageFile.LOAD_TRUNCATED_IMAGES = True


# ════════════════════ Stitching helpers ═════════════════════════════


# Top row left→right, bottom row left→right.
PANORAMA_LAYOUT: Tuple[Tuple[str, ...], Tuple[str, ...]] = (
    ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
    ("CAM_BACK_LEFT",  "CAM_BACK",  "CAM_BACK_RIGHT"),
)


def _camera_tag(path_str: str) -> str:
    m = re.search(r"__(CAM_[A-Z_]+)__", str(path_str))
    if m:
        return m.group(1)
    name = Path(str(path_str)).name.upper()
    m2 = re.search(r"(CAM_[A-Z_]+)", name)
    return m2.group(1) if m2 else "UNKNOWN_CAMERA"


def _load_label_font(size: int = 18) -> ImageFont.ImageFont:
    """Best-effort truetype font; fall back to PIL default bitmap."""
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size=size)
        except Exception:
            continue
    return ImageFont.load_default()


def stitch_six_views(
    images_by_cam: Dict[str, Image.Image],
    sub_w: int = 384,
    sub_h: int = 216,
    label_h: int = 22,
    label_pad: int = 6,
    label_font_size: int = 18,
) -> Image.Image:
    """Stitch the 6 nuScenes views into a 2×3 panorama.

    Each tile is exactly ``sub_w × sub_h`` and is overlaid with a small
    semi-opaque label bar in the top-left ("CAM_FRONT_LEFT" etc).
    Missing cams are filled with a black tile + "MISSING" label so the layout
    stays geometrically aligned.
    """
    rows = len(PANORAMA_LAYOUT)
    cols = max(len(r) for r in PANORAMA_LAYOUT)
    canvas = Image.new("RGB", (cols * sub_w, rows * sub_h), color=(0, 0, 0))
    font = _load_label_font(label_font_size)

    for r, row_cams in enumerate(PANORAMA_LAYOUT):
        for c, cam in enumerate(row_cams):
            tile = images_by_cam.get(cam)
            x0, y0 = c * sub_w, r * sub_h
            if tile is None:
                draw = ImageDraw.Draw(canvas)
                draw.rectangle((x0, y0, x0 + sub_w, y0 + sub_h), fill=(0, 0, 0))
                _draw_label(draw, x0, y0, sub_w, label_h, label_pad,
                            f"{cam} (MISSING)", font, missing=True)
                continue
            tile_resized = tile.convert("RGB").resize((sub_w, sub_h), resample=Image.BICUBIC)
            canvas.paste(tile_resized, (x0, y0))
            draw = ImageDraw.Draw(canvas)
            _draw_label(draw, x0, y0, sub_w, label_h, label_pad, cam, font)
    return canvas


def _draw_label(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    sub_w: int,
    label_h: int,
    label_pad: int,
    text: str,
    font: ImageFont.ImageFont,
    missing: bool = False,
) -> None:
    """Top-left label: dark bar + white text spanning the tile width.

    Implemented with plain ImageDraw primitives (rectangle + text); no
    alpha compositing needed, so this works across PIL minor versions.
    """
    bar_color = (140, 0, 0) if missing else (0, 0, 0)
    draw.rectangle((x0, y0, x0 + sub_w, y0 + label_h), fill=bar_color)
    text_y = y0 + max(0, (label_h - getattr(font, "size", 14)) // 2 - 1)
    draw.text(
        (x0 + label_pad, text_y),
        text,
        fill=(255, 255, 255),
        font=font,
    )


def stitch_from_paths(
    image_paths: List[str],
    image_root: Path,
    sub_w: int = 384,
    sub_h: int = 216,
) -> Image.Image:
    """Convenience wrapper: load 6 paths from disk, group by cam tag, stitch."""
    cams: Dict[str, Image.Image] = {}
    for p in image_paths:
        cam = _camera_tag(p)
        full = Path(p)
        if not full.is_absolute():
            full = image_root / p
        if not full.exists():
            continue
        cams[cam] = Image.open(full)
    return stitch_six_views(cams, sub_w=sub_w, sub_h=sub_h)


# ════════════════════ Dataset v2 ══════════════════════════════════


class PropositionDatasetV2(PropositionDataset):
    """Same supervision protocol as v1, but VLM sees ONE stitched panorama.

    Constructor adds:
        composite_view_width  (int) : width per sub-tile (default 384)
        composite_view_height (int) : height per sub-tile (default 216)
        ego_speed_provider    (Callable[[dict], float] | None) :
            optional function ``sample -> speed_kmph`` to override the
            ``ego_speed`` field in the JSON. Useful when joining nuScenes
            ego_pose meta to derive real-time speed; falls back to
            ``sample.get("ego_speed", 0.0)``.
    """

    def __init__(
        self,
        *args,
        composite_view_width: int = 384,
        composite_view_height: int = 216,
        ego_speed_provider=None,
        **kwargs,
    ):
        # Store before super().__init__ because per_view_width/height are also
        # passed (we keep them for backward-compat naming but ignore in v2).
        self.composite_view_width = max(64, int(composite_view_width))
        self.composite_view_height = max(64, int(composite_view_height))
        self.ego_speed_provider = ego_speed_provider
        super().__init__(*args, **kwargs)

    # -------------- prompt ----------------------------------------

    def _format_speed_phrase(self, sample: Dict[str, Any]) -> str:
        """DriveLMM-style speed mention. Always emit a sentence so the model
        sees a consistent slot, even when speed is zero/missing."""
        if self.ego_speed_provider is not None:
            try:
                speed = float(self.ego_speed_provider(sample))
            except Exception:
                speed = float(sample.get("ego_speed", 0.0) or 0.0)
        else:
            speed = float(sample.get("ego_speed", 0.0) or 0.0)
        return f"Current ego vehicle speed: {speed:.2f} km/h."

    def _build_prompt(self, sample: Dict[str, Any], num_images: int = 1) -> str:
        layout_hint = (
            "The image above is a 2x3 stitched panorama of the ego vehicle's "
            "surrounding camera views.\n"
            "Top row (left to right): FRONT_LEFT, FRONT, FRONT_RIGHT.\n"
            "Bottom row (left to right): BACK_LEFT, BACK, BACK_RIGHT.\n"
            "Each sub-view is labeled in its top-left corner."
        )
        speed_phrase = self._format_speed_phrase(sample)
        vision_slot = "<|vision_start|><|image_pad|><|vision_end|>\n"

        custom_prompt_text = str(sample.get("custom_prompt_text", "")).strip()
        if custom_prompt_text:
            return (
                f"{vision_slot}"
                f"{layout_hint}\n"
                f"{speed_phrase}\n"
                f"{custom_prompt_text}"
            )

        knowledge_type = self._knowledge_type_text(
            str(sample.get("question_template", "safe driving"))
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
            f"{vision_slot}"
            f"{layout_hint}\n"
            f"{speed_phrase}\n"
            "You are an autonomous driving safety expert. "
            "Based on the stitched panorama (use the top/bottom row layout to "
            "reason about the surrounding scene), identify which environmental "
            f"information should be prioritized in order to {knowledge_type}. "
            "Output format requirement: first provide step-by-step reasoning in plain text "
            "(referring to specific views by name when helpful, e.g. 'front-left', 'back-right'), "
            "then output <concept_bos> followed by relevant concept tokens and end with <concept_eos>."
            f"{concept_hint}"
        )

    # -------------- __getitem__ override --------------------------

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        image_list = sample.get("images", sample.get("image", []))
        if not isinstance(image_list, list) or len(image_list) == 0:
            raise ValueError(f"Sample has no images: sample_id={sample.get('sample_id', 'unknown')}")

        # Group by camera tag, load all 6.
        cams: Dict[str, Image.Image] = {}
        for img_path in image_list:
            full = self._resolve_image_path(str(img_path))
            if not full.exists():
                raise FileNotFoundError(
                    f"Missing image for sample {sample.get('sample_id', 'unknown')}: {full}"
                )
            cam_tag = _camera_tag(str(img_path))
            with Image.open(full) as fh:
                cams[cam_tag] = fh.convert("RGB").copy()

        stitched = stitch_six_views(
            cams,
            sub_w=self.composite_view_width,
            sub_h=self.composite_view_height,
        )

        prompt = self._build_prompt(sample, num_images=1)
        proc_kwargs: Dict[str, Any] = dict(
            text=[prompt],
            images=[stitched],
            return_tensors="pt",
            truncation=False,
            padding=False,
            return_mm_token_type_ids=True,
        )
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

        ego_ext = self.ego_states.get(sample.get("sample_id", ""), {})
        ego_state = torch.tensor(
            [
                ego_ext.get("speed", sample.get("ego_speed", 0.0)),
                ego_ext.get("steering_angle", 0.0),
                ego_ext.get("acceleration", 0.0),
                ego_ext.get("yaw_rate", 0.0),
            ],
            dtype=torch.float32,
        )

        question_id = torch.tensor(sample.get("question_template_id", -1), dtype=torch.long)

        # NCP target: same as v1
        concept_tokens = self._build_target_concept_token_ids(sample)
        if concept_tokens:
            target_input = torch.tensor(
                [self.concept_bos_token_id] + concept_tokens + [self.concept_eos_token_id],
                dtype=torch.long,
            )
            # Bug 4 fix preserved: BOS is supervised.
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
        mm_token_type_ids = torch.cat(
            [mm_token_type_ids, torch.zeros_like(target_input)], dim=0
        )
        labels = torch.full_like(input_ids, fill_value=CONCEPT_PAD_ID)
        tgt_start = int(prompt_input_ids.shape[0])
        labels[tgt_start:] = target_labels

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
            "n_views": torch.tensor(1, dtype=torch.long),  # one stitched image
        }


__all__ = [
    "PropositionDatasetV2",
    "stitch_six_views",
    "stitch_from_paths",
    "PANORAMA_LAYOUT",
    "collate_fn",
    "CONCEPT_PAD_ID",
]
