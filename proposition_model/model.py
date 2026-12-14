"""Proposition Activation Model – Native VLM autoregressive NCP.

Trains next-concept prediction by directly using Qwen VLM causal LM loss:
`qwen_vlm(input_ids, attention_mask, mm_token_type_ids, pixel_values, image_grid_thw, labels)`.
"""
from __future__ import annotations

import gc
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PretrainedConfig, PreTrainedModel
from transformers.utils import ModelOutput

from .dataset import CONCEPT_PAD_ID

_LOCAL_MODEL_PATH_CACHE: Dict[str, str] = {}


def _normalize_local_model_path(model_name_or_path: str) -> str:
    """Adapt locally exported checkpoint layout for HF loading when needed."""
    path = Path(model_name_or_path)
    if not path.is_dir():
        return model_name_or_path
    cache_key = str(path.resolve())
    if cache_key in _LOCAL_MODEL_PATH_CACHE:
        return _LOCAL_MODEL_PATH_CACHE[cache_key]

    has_canonical = (path / "model.safetensors").exists() or (
        path / "model.safetensors.index.json"
    ).exists()
    if has_canonical:
        _LOCAL_MODEL_PATH_CACHE[cache_key] = str(path)
        return str(path)

    shard_files = sorted(path.glob("model.safetensors-*-of-*.safetensors"))
    if len(shard_files) != 1:
        _LOCAL_MODEL_PATH_CACHE[cache_key] = str(path)
        return str(path)

    tmp_dir = Path(tempfile.mkdtemp(prefix="qwen_ckpt_adapt_"))
    for item in path.iterdir():
        if item.is_dir():
            continue
        dst = tmp_dir / item.name
        try:
            os.symlink(item, dst)
        except OSError:
            with open(item, "rb") as src_f, open(dst, "wb") as dst_f:
                dst_f.write(src_f.read())

    canonical = tmp_dir / "model.safetensors"
    if not canonical.exists():
        try:
            os.symlink(shard_files[0], canonical)
        except OSError:
            with open(shard_files[0], "rb") as src_f, open(canonical, "wb") as dst_f:
                dst_f.write(src_f.read())

    adapted = str(tmp_dir)
    print(f"[ModelLoad] Adapted checkpoint path for HF loader: {adapted}")
    _LOCAL_MODEL_PATH_CACHE[cache_key] = adapted
    return adapted


def _load_qwen_conditional_model(model_name_or_path: str, torch_dtype: torch.dtype):
    """Load a Qwen VL-style model with parameter-name-safe strategy."""
    load_errors: List[str] = []
    model_path = _normalize_local_model_path(model_name_or_path)

    try:
        from transformers import AutoModelForImageTextToText

        loaded = AutoModelForImageTextToText.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            output_loading_info=True,
        )
        if isinstance(loaded, tuple) and len(loaded) == 2:
            model, loading_info = loaded
            missing_n = len(loading_info.get("missing_keys", []) or [])
            unexpected_n = len(loading_info.get("unexpected_keys", []) or [])
            if missing_n or unexpected_n:
                print(
                    "[WARN] Transformers loader reports parameter mismatch: "
                    f"missing={missing_n}, unexpected={unexpected_n}"
                )
        else:
            model = loaded

        if _extract_visual_module(model) is None:
            raise RuntimeError(
                "Transformers loaded a model without visual module; "
                "cannot initialize vision tower from this checkpoint."
            )
        return model
    except Exception as exc:
        load_errors.append(f"AutoModelForImageTextToText: {exc}")

    try:
        from modelscope import AutoModel as MsAutoModel

        model = MsAutoModel.from_pretrained(
            model_path, trust_remote_code=True, torch_dtype=torch_dtype,
        )
        if _extract_visual_module(model) is None:
            raise RuntimeError(
                "ModelScope loaded a model without visual module."
            )
        return model
    except Exception as exc:
        load_errors.append(f"ModelScope AutoModel: {exc}")

    candidate_class_names = [
        "Qwen3_5ForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen2VLForConditionalGeneration",
    ]
    for cls_name in candidate_class_names:
        try:
            module = __import__("transformers", fromlist=[cls_name])
            cls = getattr(module, cls_name)
            return cls.from_pretrained(
                model_path, torch_dtype=torch_dtype, trust_remote_code=True,
            )
        except Exception as exc:
            load_errors.append(f"{cls_name}: {exc}")

    raise RuntimeError(
        "Failed to load qwen multimodal model. Tried loaders:\n- "
        + "\n- ".join(load_errors)
    )


def _resolve_init_device(device: str = "auto") -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return device


def _extract_visual_module(model: nn.Module) -> Optional[nn.Module]:
    """Return visual encoder across Qwen wrapper variants."""
    visual = getattr(model, "visual", None)
    if visual is not None:
        return visual
    inner_model = getattr(model, "model", None)
    if inner_model is not None:
        inner_visual = getattr(inner_model, "visual", None)
        if inner_visual is not None:
            return inner_visual
    return None


# ═══════════════════════ Config ══════════════════════════════


class PropositionActivationConfig(PretrainedConfig):
    model_type = "proposition_activation"

    def __init__(
        self,
        qwen_model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        n_props: int = 64,
        freeze_vision: bool = True,
        lm_hidden_size: int = 3584,
        label_smoothing: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.qwen_model_name = qwen_model_name
        self.n_props = n_props
        self.freeze_vision = freeze_vision
        self.lm_hidden_size = lm_hidden_size
        self.label_smoothing = label_smoothing
        self.concept_vocab_size = n_props + 2


# ═══════════════════════ Output ══════════════════════════════


@dataclass
class PropositionActivationOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None


# ═══════════════════ Main Model ══════════════════════════════


class PropositionActivationModel(PreTrainedModel):
    config_class = PropositionActivationConfig

    def __init__(self, config: PropositionActivationConfig):
        super().__init__(config)

        # Qwen multimodal backbone (initialized lazily, saved with SFT weights)
        self.qwen_vlm: Optional[nn.Module] = None
        self.image_token_id: Optional[int] = None
        self.concept_bos_token_id: Optional[int] = None
        self.concept_eos_token_id: Optional[int] = None
        self.concept_pad_token_id: int = 0
        self.concept_token_ids: Set[int] = set()
        self.token_to_local_prop_id: Dict[int, int] = {}
        self.num_beams: int = 1
        self.post_init()

    @staticmethod
    def _is_peft_model(module: nn.Module) -> bool:
        return hasattr(module, "peft_config") and hasattr(module, "save_pretrained")

    def _init_weights(self, module: nn.Module) -> None:
        std = 0.02
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, std=std)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def init_vision_tower(
        self,
        qwen_model_name: Optional[str] = None,
        freeze: Optional[bool] = None,
        device: str = "auto",
        freeze_lm: bool = True,
    ) -> None:
        """Load Qwen VL model (initialize before restoring SFT weights)."""
        name = qwen_model_name or self.config.qwen_model_name
        freeze = freeze if freeze is not None else self.config.freeze_vision

        target_device = _resolve_init_device(device)
        print(f"[init_vision_tower] Loading {name} on {target_device} …")
        full_model = _load_qwen_conditional_model(name, torch_dtype=torch.bfloat16)
        full_model = full_model.to(target_device)

        visual = _extract_visual_module(full_model)
        if visual is None:
            raise RuntimeError(
                f"Loaded model '{name}' has no visual module. "
                "Please provide a Qwen vision-language checkpoint."
            )
        if freeze_lm:
            full_model.eval()
            for p in full_model.parameters():
                p.requires_grad = False
        elif freeze:
            for p in visual.parameters():
                p.requires_grad = False
            print("[init_vision_tower] freeze_vision=True: visual tower parameters are frozen.")
        self.qwen_vlm = full_model
        # The VLM is attached after post_init, so register its shared weights here.
        if hasattr(self, "all_tied_weights_keys"):
            for target, source in getattr(full_model, "all_tied_weights_keys", {}).items():
                self.all_tied_weights_keys[f"qwen_vlm.{target}"] = f"qwen_vlm.{source}"

        qcfg = getattr(full_model, "config", None)
        image_token_id = getattr(qcfg, "image_token_id", None) if qcfg is not None else None
        if image_token_id is None:
            raise RuntimeError("Could not resolve Qwen image_token_id from model config.")
        self.image_token_id = int(image_token_id)

        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        print("[init_vision_tower] Done. Qwen native multimodal bridge enabled.")

    def resize_concept_token_embeddings(self, new_vocab_size: int) -> None:
        if self.qwen_vlm is None:
            raise RuntimeError("qwen_vlm not initialized; call init_vision_tower first.")
        self.qwen_vlm.resize_token_embeddings(new_vocab_size)

    def _blocked_multimodal_generation_tokens(self) -> List[int]:
        if self.qwen_vlm is None:
            return []
        qcfg = getattr(self.qwen_vlm, "config", None)
        blocked: List[int] = []
        for name in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
        ):
            v = getattr(qcfg, name, None) if qcfg is not None else None
            if v is None:
                continue
            try:
                blocked.append(int(v))
            except Exception:
                continue
        # unique + sorted for stable logging/debugging
        return sorted(set(blocked))

    def enable_embedding_finetune(self) -> None:
        """When backbone is frozen, still allow learning newly-added concept tokens."""
        if self.qwen_vlm is None:
            return
        input_emb = self.qwen_vlm.get_input_embeddings()
        if input_emb is not None:
            input_emb.weight.requires_grad = True
        output_emb = self.qwen_vlm.get_output_embeddings()
        if output_emb is not None and hasattr(output_emb, "weight"):
            output_emb.weight.requires_grad = True

    def set_concept_decoding_config(
        self,
        concept_bos_token_id: int,
        concept_eos_token_id: int,
        concept_pad_token_id: int,
        concept_token_ids: Dict[int, int],
    ) -> None:
        """Register concept-token constraints for inference-time constrained decoding."""
        self.concept_bos_token_id = int(concept_bos_token_id)
        self.concept_eos_token_id = int(concept_eos_token_id)
        self.concept_pad_token_id = int(concept_pad_token_id)
        self.token_to_local_prop_id = {int(tok): int(local) for local, tok in concept_token_ids.items()}
        self.concept_token_ids = set(self.token_to_local_prop_id.keys())

    def enable_lora(
        self,
        r: int = 8,
        alpha: int = 16,
        dropout: float = 0.1,
        target_modules: Optional[Sequence[str]] = None,
        bias: str = "none",
        modules_to_save: Optional[Sequence[str]] = None,
    ) -> None:
        if self.qwen_vlm is None:
            raise RuntimeError("qwen_vlm not initialized; call init_vision_tower first.")
        if self._is_peft_model(self.qwen_vlm):
            print("[LoRA] qwen_vlm is already wrapped with PEFT; skipping.")
            return
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except Exception as exc:
            raise RuntimeError(
                "LoRA requires `peft`. Install with `pip install peft`."
            ) from exc
        targets = [str(x).strip() for x in (target_modules or []) if str(x).strip()]
        if not targets:
            targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(r),
            lora_alpha=int(alpha),
            lora_dropout=float(dropout),
            bias=str(bias),
            target_modules=targets,
            modules_to_save=[str(x).strip() for x in (modules_to_save or []) if str(x).strip()] or None,
        )
        self.qwen_vlm = get_peft_model(self.qwen_vlm, lora_cfg)
        if hasattr(self.qwen_vlm, "print_trainable_parameters"):
            self.qwen_vlm.print_trainable_parameters()
        print(
            "[LoRA] enabled with "
            f"r={r}, alpha={alpha}, dropout={dropout}, targets={targets}, bias={bias}"
        )

    def save_lora_adapter(self, output_dir: str) -> Optional[str]:
        if self.qwen_vlm is None or not self._is_peft_model(self.qwen_vlm):
            return None
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.qwen_vlm.save_pretrained(str(out))
        return str(out)

    def load_lora_adapter(self, adapter_dir: str, is_trainable: bool = True) -> None:
        if self.qwen_vlm is None:
            raise RuntimeError("qwen_vlm not initialized; call init_vision_tower first.")
        adapter_path = Path(adapter_dir)
        if not adapter_path.exists():
            raise FileNotFoundError(f"LoRA adapter dir not found: {adapter_dir}")
        try:
            from peft import PeftModel
        except Exception as exc:
            raise RuntimeError(
                "Loading LoRA adapter requires `peft`. Install with `pip install peft`."
            ) from exc
        self.qwen_vlm = PeftModel.from_pretrained(
            self.qwen_vlm,
            str(adapter_path),
            is_trainable=is_trainable,
        )
        print(f"[LoRA] loaded adapter from: {adapter_path}")

    def forward(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        mm_token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        ego_state: Optional[torch.Tensor] = None,
        question_id: Optional[torch.Tensor] = None,
        n_views_per_sample: Optional[torch.Tensor] = None,
        labels_multihot: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> PropositionActivationOutput:
        if self.qwen_vlm is None or self.image_token_id is None:
            raise RuntimeError(
                "VLM backbone not initialized. Please enable --init_from_qwen."
            )
        if input_ids is None or attention_mask is None or mm_token_type_ids is None:
            raise ValueError(
                "input_ids, attention_mask and mm_token_type_ids are required."
            )
        qwen = self.qwen_vlm
        qwen_device = next(qwen.parameters()).device
        qwen_dtype = next(qwen.parameters()).dtype
        inputs = {
            "input_ids": input_ids.to(qwen_device),
            "attention_mask": attention_mask.to(qwen_device),
            "mm_token_type_ids": mm_token_type_ids.to(qwen_device),
            "pixel_values": pixel_values.to(qwen_device, dtype=qwen_dtype),
            "image_grid_thw": image_grid_thw.to(qwen_device),
            "use_cache": False,
            "return_dict": True,
        }
        if labels is not None:
            inputs["labels"] = labels.to(qwen_device)
        out = qwen(**inputs)
        loss = out.loss if labels is not None else None
        if loss is not None and self.config.label_smoothing > 0:
            # Optional additive smoothing term on top of model's CE.
            logits = out.logits
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = inputs["labels"][..., 1:].contiguous()
            ce_ls = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=CONCEPT_PAD_ID,
                label_smoothing=float(self.config.label_smoothing),
            )
            loss = ce_ls
        return PropositionActivationOutput(loss=loss, logits=out.logits)

    @staticmethod
    def _generate_with_optional_mm_token_type_ids(qwen: nn.Module, **kwargs):
        """Call generate, retrying without mm_token_type_ids for Qwen variants that reject it."""
        try:
            return qwen.generate(**kwargs)
        except ValueError as exc:
            msg = str(exc)
            if "mm_token_type_ids" not in msg or "not used by the model" not in msg:
                raise
            retry_kwargs = dict(kwargs)
            retry_kwargs.pop("mm_token_type_ids", None)
            return qwen.generate(**retry_kwargs)

    @torch.no_grad()
    def generate_constrained_concepts(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        max_new_tokens: int = 32,
    ) -> List[List[int]]:
        """Constrained decoding: only concept tokens + EOS are allowed."""
        if self.qwen_vlm is None or self.image_token_id is None:
            raise RuntimeError("VLM backbone not initialized.")
        if self.concept_bos_token_id is None or self.concept_eos_token_id is None:
            raise RuntimeError("Concept decoding config missing. Call set_concept_decoding_config first.")
        allowed_ids = set(self.concept_token_ids)
        allowed_ids.add(self.concept_eos_token_id)
        qwen = self.qwen_vlm
        qwen_device = next(qwen.parameters()).device
        qwen_dtype = next(qwen.parameters()).dtype
        prompt_ids = input_ids.to(qwen_device)
        prompt_mask = attention_mask.to(qwen_device)
        prompt_mm = mm_token_type_ids.to(qwen_device)
        # Start generation after appending BOS concept token.
        bos_col = torch.full(
            (prompt_ids.shape[0], 1),
            fill_value=self.concept_bos_token_id,
            dtype=prompt_ids.dtype,
            device=qwen_device,
        )
        gen_input_ids = torch.cat([prompt_ids, bos_col], dim=1)
        gen_attention = torch.cat(
            [prompt_mask, torch.ones_like(bos_col)], dim=1
        )
        gen_mm = torch.cat(
            [prompt_mm, torch.zeros_like(bos_col)], dim=1
        )

        allowed_sorted = sorted(allowed_ids)

        def _prefix_allowed_tokens_fn(batch_id: int, input_ids_partial: torch.Tensor) -> List[int]:
            return allowed_sorted

        blocked_tokens = self._blocked_multimodal_generation_tokens()
        generated = self._generate_with_optional_mm_token_type_ids(
            qwen,
            input_ids=gen_input_ids,
            attention_mask=gen_attention,
            mm_token_type_ids=gen_mm,
            pixel_values=pixel_values.to(qwen_device, dtype=qwen_dtype),
            image_grid_thw=image_grid_thw.to(qwen_device),
            do_sample=False,
            max_new_tokens=max_new_tokens,
            eos_token_id=self.concept_eos_token_id,
            pad_token_id=self.concept_pad_token_id,
            prefix_allowed_tokens_fn=_prefix_allowed_tokens_fn,
            suppress_tokens=blocked_tokens if blocked_tokens else None,
            use_cache=False,
        )
        # Parse only newly generated tokens after appended BOS.
        start = gen_input_ids.shape[1]
        out_local_ids: List[List[int]] = []
        for row in generated:
            seq = row[start:].tolist()
            local_ids: List[int] = []
            for tok in seq:
                if tok == self.concept_eos_token_id:
                    break
                local = self.token_to_local_prop_id.get(int(tok))
                if local is not None:
                    local_ids.append(local)
            # deduplicate while preserving order
            seen = set()
            dedup = []
            for lid in local_ids:
                if lid in seen:
                    continue
                seen.add(lid)
                dedup.append(lid)
            out_local_ids.append(dedup)
        return out_local_ids

    @staticmethod
    def _dedup_local_prop_ids(local_ids: List[int]) -> List[int]:
        seen: Set[int] = set()
        dedup: List[int] = []
        for lid in local_ids:
            if lid in seen:
                continue
            seen.add(lid)
            dedup.append(lid)
        return dedup

    def _parse_concept_local_ids_from_token_list(self, token_list: List[int]) -> List[int]:
        out: List[int] = []
        for tok in token_list:
            if tok == self.concept_eos_token_id:
                break
            lid = self.token_to_local_prop_id.get(int(tok))
            if lid is not None:
                out.append(lid)
        return self._dedup_local_prop_ids(out)

    def _pad_prefix_batch(
        self,
        prefix_rows: List[torch.Tensor],
        prompt_mm_rows: List[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """Left-pad 1D prefix rows to [B, Lmax] for decoder-only batched generation."""
        pad_id = int(self.concept_pad_token_id)
        max_len = max(int(r.shape[0]) for r in prefix_rows)
        bsz = len(prefix_rows)
        prefix_ids = torch.full((bsz, max_len), fill_value=pad_id, dtype=dtype, device=device)
        prefix_attn = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        prefix_mm = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        for i, row in enumerate(prefix_rows):
            plen = int(row.shape[0])
            start = max_len - plen
            prefix_ids[i, start:] = row.to(device=device, dtype=dtype)
            prefix_attn[i, start:] = 1
            mm_row = prompt_mm_rows[i]
            copy_len = min(plen, int(mm_row.shape[0]))
            if copy_len > 0:
                prefix_mm[i, start : start + copy_len] = mm_row[:copy_len].to(device=device)
        return prefix_ids, prefix_attn, prefix_mm, max_len

    @torch.no_grad()
    def generate_reasoning_and_concepts(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        mm_token_type_ids: torch.Tensor,
        reasoning_max_new_tokens: int = 192,
        concept_max_new_tokens: int = 32,
        prompt_lengths: Optional[List[int]] = None,
        prompt_starts: Optional[List[int]] = None,
    ) -> Tuple[List[List[int]], List[List[int]]]:
        """Two-stage batched inference (B>=1).

        1) Free-generate CoT text (expects model to emit <concept_bos> boundary).
        2) Constrained-generate concept tokens after <concept_bos>.
        """
        if self.qwen_vlm is None or self.image_token_id is None:
            raise RuntimeError("VLM backbone not initialized.")
        if self.concept_bos_token_id is None or self.concept_eos_token_id is None:
            raise RuntimeError("Concept decoding config missing. Call set_concept_decoding_config first.")

        qwen = self.qwen_vlm
        qwen_device = next(qwen.parameters()).device
        qwen_dtype = next(qwen.parameters()).dtype
        allowed_ids = set(self.concept_token_ids)
        allowed_ids.add(self.concept_eos_token_id)
        allowed_sorted = sorted(allowed_ids)

        def _prefix_allowed_tokens_fn(batch_id: int, input_ids_partial: torch.Tensor) -> List[int]:
            return allowed_sorted

        p_ids = input_ids.to(qwen_device)
        p_attn = attention_mask.to(qwen_device)
        p_mm = mm_token_type_ids.to(qwen_device)
        p_pv = pixel_values.to(qwen_device, dtype=qwen_dtype)
        p_grid = image_grid_thw.to(qwen_device)
        blocked_tokens = self._blocked_multimodal_generation_tokens()

        B = int(p_ids.shape[0])
        if prompt_lengths is None:
            prompt_lengths = [max(1, int(x)) for x in p_attn.sum(dim=1).tolist()]
        else:
            prompt_lengths = [max(1, int(x)) for x in prompt_lengths]
        if prompt_starts is None:
            prompt_starts = [0 for _ in range(B)]
        else:
            prompt_starts = [max(0, int(x)) for x in prompt_starts]

        reasoning_batch: List[List[int]] = [[] for _ in range(B)]
        prefix_rows: List[torch.Tensor] = []
        prompt_mm_rows: List[torch.Tensor] = []

        if reasoning_max_new_tokens > 0:
            # Bug 3 fix (a): suppress concept-only tokens during the free CoT
            # generation. <concept_bos> is intentionally *kept* available so
            # the model can emit the boundary; <concept_*> proposition tokens
            # and <concept_eos> must not appear inside reasoning text or the
            # decoded CoT becomes garbage.
            cot_blocked = list(blocked_tokens)
            cot_blocked.extend(int(t) for t in self.concept_token_ids)
            if self.concept_eos_token_id is not None:
                cot_blocked.append(int(self.concept_eos_token_id))
            cot_blocked = sorted(set(cot_blocked))
            free = self._generate_with_optional_mm_token_type_ids(
                qwen,
                input_ids=p_ids,
                attention_mask=p_attn,
                mm_token_type_ids=p_mm,
                pixel_values=p_pv,
                image_grid_thw=p_grid,
                do_sample=False,
                num_beams=self.num_beams,
                early_stopping=True,
                max_new_tokens=reasoning_max_new_tokens,
                pad_token_id=self.concept_pad_token_id,
                suppress_tokens=cot_blocked if cot_blocked else None,
                use_cache=True,
            )
            for b in range(B):
                pstart = prompt_starts[b]
                plen = prompt_lengths[b]
                pend = pstart + plen
                cont = free[b, pend:].tolist()
                prompt_slice = p_ids[b, pstart:pend]
                prompt_mm_slice = p_mm[b, pstart:pend]
                if self.concept_bos_token_id in cont:
                    bos_pos = cont.index(self.concept_bos_token_id)
                    reasoning_batch[b] = [int(t) for t in cont[:bos_pos]]
                    new_tokens = torch.tensor(
                        cont[: bos_pos + 1], dtype=p_ids.dtype, device=qwen_device
                    )
                    prefix_rows.append(torch.cat([prompt_slice, new_tokens], dim=0))
                else:
                    # Bug 3 fix (b): when the CoT-stage output never produced
                    # <concept_bos>, we previously discarded the entire `cont`
                    # and fed only `prompt + [BOS]` to stage 2. That stripped
                    # the reasoning context the model expects to attend to
                    # while predicting concept tokens. Keep the generated CoT
                    # and append BOS at the end.
                    reasoning_batch[b] = [int(t) for t in cont]
                    if cont:
                        cont_tensor = torch.tensor(
                            cont + [self.concept_bos_token_id],
                            dtype=p_ids.dtype,
                            device=qwen_device,
                        )
                        prefix_rows.append(torch.cat([prompt_slice, cont_tensor], dim=0))
                    else:
                        bos_col = torch.tensor(
                            [self.concept_bos_token_id],
                            dtype=p_ids.dtype,
                            device=qwen_device,
                        )
                        prefix_rows.append(torch.cat([prompt_slice, bos_col], dim=0))
                prompt_mm_rows.append(prompt_mm_slice)
        else:
            for b in range(B):
                pstart = prompt_starts[b]
                plen = prompt_lengths[b]
                pend = pstart + plen
                bos_col = torch.tensor(
                    [self.concept_bos_token_id], dtype=p_ids.dtype, device=qwen_device
                )
                prefix_rows.append(torch.cat([p_ids[b, pstart:pend], bos_col], dim=0))
                prompt_mm_rows.append(p_mm[b, pstart:pend])

        prefix_ids, prefix_attn, prefix_mm, prefix_max_len = self._pad_prefix_batch(
            prefix_rows=prefix_rows,
            prompt_mm_rows=prompt_mm_rows,
            device=qwen_device,
            dtype=p_ids.dtype,
        )
        concept_gen = self._generate_with_optional_mm_token_type_ids(
            qwen,
            input_ids=prefix_ids,
            attention_mask=prefix_attn,
            mm_token_type_ids=prefix_mm,
            pixel_values=p_pv,
            image_grid_thw=p_grid,
            do_sample=False,
            num_beams=self.num_beams,
            early_stopping=True,
            max_new_tokens=concept_max_new_tokens,
            eos_token_id=self.concept_eos_token_id,
            pad_token_id=self.concept_pad_token_id,
            prefix_allowed_tokens_fn=_prefix_allowed_tokens_fn,
            suppress_tokens=blocked_tokens if blocked_tokens else None,
            use_cache=True,
        )
        concept_batch: List[List[int]] = []
        for b in range(B):
            seq = concept_gen[b, prefix_max_len:].tolist()
            concept_batch.append(self._parse_concept_local_ids_from_token_list(seq))
        return reasoning_batch, concept_batch
