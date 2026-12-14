#!/usr/bin/env python3
"""Training script – native VLM autoregressive NCP with HuggingFace Trainer."""
from __future__ import annotations

import gc
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import HfArgumentParser, Trainer, TrainerCallback, TrainingArguments
try:
    from transformers.trainer_optimizer import is_optimizer_factory
except ModuleNotFoundError:
    def is_optimizer_factory(_optimizer_cls: Any) -> bool:
        return False
from transformers.utils import is_sagemaker_mp_enabled

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from proposition_model.dataset import CONCEPT_PAD_ID, collate_fn
# Use V2 dataset (stitched 2x3 panorama + ego speed in prompt) as the
# canonical training-time dataset. PropositionDatasetV2 subclasses the shared
# dataset base, so the collate_fn remains compatible.
from proposition_model.dataset_v2 import PropositionDatasetV2 as PropositionDataset
from proposition_model.model import (
    PropositionActivationConfig,
    PropositionActivationModel,
)
# Shared evaluation helpers live in eval_utils.py so that test.py can run
# without importing train.py. Train re-uses them under their original
# private names to keep the existing surface stable for callers.
from proposition_model.scene_data import train_rules
from proposition_model.eval_utils import (
    build_compute_metrics,
    build_mixed_train_records as _build_mixed_train_records,
    constrained_decode_prop_sets as _constrained_decode_prop_sets,
    decode_concept_logits_to_multihot as _decode_concept_logits_to_multihot,
    calc_set_metrics as _calc_set_metrics,
    extract_step_by_step_reasoning as _extract_step_by_step_reasoning,
    get_processor as _get_processor,
    infer_action_template_from_question as _infer_action_template_from_question,
    init_concept_token_embeddings_from_text as _init_concept_token_embeddings_from_text,
    load_checkpoint_state_dict as _load_checkpoint_state_dict,
    load_model_from_checkpoint as _load_model_from_checkpoint,
    load_train_samples as _load_train_samples,
    local_ids_to_prop_names as _local_ids_to_prop_names,
    parse_split_ratio as _parse_split_ratio,
    preprocess_logits_for_metrics as _preprocess_logits_for_metrics,
    resolve_split_paths as _resolve_split_paths,
    select_topk_props_by_template as _select_topk_props_by_template,
)

DEFAULT_LOCAL_QWEN = "Qwen/Qwen3.5-4B"


# ─────────────────── CLI Arguments ───────────────────────────


@dataclass
class DataArguments:
    train_data: str = field(default="proposition_model/train_data.json")
    val_data: str = field(default="")
    test_data: str = field(default="")
    prop_vocab: str = field(default="proposition_model/prop_vocab.json")
    image_root: str = field(default="/path/to/nuscenes")
    ego_state_file: str = field(default="")
    split_ratio: str = field(default="7:1:2")
    split_seed: int = field(default=42)
    split_output_dir: str = field(default="proposition_model/splits")
    kb_dir: str = field(default="driving_knowledge_pipeline/knowledge_bases")
    test_metrics_output: str = field(default="")
    per_view_width: int = field(default=384)
    per_view_height: int = field(default=216)
    prompt_max_length: int = field(default=64)
    prompt_concept_examples_k: int = field(
        default=64,
        metadata={"help": "Max number of optional concept names appended into the prompt."},
    )
    drivelmm_train_data: str = field(default="drivelmmo1/DriveLMMo1_TRAIN.json")
    mix_with_drivelmm: bool = field(
        default=True,
        metadata={"help": "Use mixed training with DriveLMM raw QA + KB-covered action NCP."},
    )
    sample_outputs_count: int = field(
        default=10,
        metadata={"help": "Number of test samples to dump with reasoning + concept predictions."},
    )
    sample_outputs_json: str = field(
        default="",
        metadata={"help": "Path for sample_outputs JSON; default <output_dir>/sample_outputs.json"},
    )


@dataclass
class ModelArguments:
    qwen_model: str = field(default=DEFAULT_LOCAL_QWEN)
    qwen_init_device: str = field(
        default="auto",
        metadata={"help": "Device used for Qwen init stage: auto|cpu|cuda:0"},
    )
    label_smoothing: float = field(default=0.0)
    constrained_max_new_tokens: int = field(
        default=24,
        metadata={"help": "Max generated concept tokens for constrained decoding"},
    )
    constrained_reasoning_max_new_tokens: int = field(
        default=192,
        metadata={"help": "Max generated tokens for free CoT generation before concept decoding"},
    )
    init_from_qwen: bool = field(default=True)
    freeze_qwen_lm: bool = field(
        default=False,
        metadata={"help": "Whether to freeze Qwen multimodal backbone parameters"},
    )
    freeze_qwen_vision: bool = field(
        default=False,
        metadata={"help": "Whether to freeze Qwen visual tower parameters only."},
    )
    backbone_lr_mult: float = field(
        default=1.0,
        metadata={
            "help": "When backbone is trainable, multiply global LR by this for qwen_vlm params. "
            "Set 1.0 to disable grouping."
        },
    )
    resume_from: str = field(default="", metadata={"help": "HF checkpoint dir to resume from"})
    top_k_per_template: int = field(
        default=64,
        metadata={"help": "Train only top-k frequent labels per question_template"},
    )
    concept_loss_weight: float = field(
        default=3.0,
        metadata={
            "help": "Loss multiplier on concept/eos tokens relative to reasoning text tokens."
        },
    )
    debug_nan_grad: bool = field(
        default=False,
        metadata={"help": "Print non-finite gradient parameter names during training"},
    )
    debug_nan_topk: int = field(
        default=8,
        metadata={"help": "Max number of bad-gradient parameters to print per step"},
    )
    sanitize_non_finite_grads: bool = field(
        default=True,
        metadata={"help": "Replace NaN/Inf gradients with zero after backward"},
    )
    use_lora: bool = field(
        default=False,
        metadata={"help": "Enable LoRA adapters on Qwen LM attention layers."},
    )
    lora_r: int = field(default=8)
    lora_alpha: int = field(default=16)
    lora_dropout: float = field(default=0.1)
    lora_target_modules: str = field(
        default="q_proj,k_proj,v_proj,o_proj",
        metadata={"help": "Comma-separated target module names for LoRA."},
    )
    lora_bias: str = field(
        default="none",
        metadata={"help": "LoRA bias mode: none|all|lora_only"},
    )
    lora_modules_to_save: str = field(
        default="",
        metadata={"help": "Comma-separated modules to keep trainable/save with adapter."},
    )
    lora_adapter_dir: str = field(
        default="",
        metadata={"help": "Optional LoRA adapter dir to load before training."},
    )


@dataclass
class ForgeTrainingArguments(TrainingArguments):
    """Paper-aligned SFT defaults; every value remains CLI-overridable."""

    output_dir: str = field(default="outputs/proposition_model")
    per_device_train_batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=2)
    learning_rate: float = field(default=1e-5)
    num_train_epochs: float = field(default=10.0)
    warmup_ratio: float = field(default=0.05)
    max_grad_norm: float = field(default=1.0)
    bf16: bool = field(default=True)
    fp16: bool = field(default=False)


# ─────────────────── TensorBoard logdir guard ────────────────


def _tensorboard_logdir_candidates(
    training_args: TrainingArguments, output_dir: Path
) -> List[str]:
    raw: List[Optional[str]] = [
        getattr(training_args, "logging_dir", None),
        os.environ.get("TENSORBOARD_LOGGING_DIR"),
        str(output_dir / "tensorboard"),
        str(output_dir / "runs"),
    ]
    seen: set[str] = set()
    out: List[str] = []
    for p in raw:
        if not p or not str(p).strip():
            continue
        resolved = str(Path(p).expanduser().resolve())
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return out


def _ensure_tb_logdirs(paths: List[str]) -> None:
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)


class EnsureTensorBoardLogdirCallback(TrainerCallback):
    def __init__(self, paths: List[str]) -> None:
        self.paths = list(paths)

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            _ensure_tb_logdirs(self.paths)
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.is_world_process_zero:
            _ensure_tb_logdirs(self.paths)
        return control


# ─────────────────── Custom Trainer ──────────────────────────


class PropositionTrainer(Trainer):
    """NCP Trainer: label_names → labels + labels_multihot for eval."""

    def __init__(self, *args, **kwargs):
        self.debug_nan_grad = bool(kwargs.pop("debug_nan_grad", False))
        self.debug_nan_topk = int(kwargs.pop("debug_nan_topk", 8))
        self.sanitize_non_finite_grads = bool(kwargs.pop("sanitize_non_finite_grads", True))
        self.backbone_lr_mult = float(kwargs.pop("backbone_lr_mult", 1.0))
        self.concept_loss_weight = float(kwargs.pop("concept_loss_weight", 1.0))
        self.num_props = int(kwargs.pop("num_props", 0))
        self._train_reasoning_loss_sum = 0.0
        self._train_reasoning_token_count = 0
        self._train_nce_loss_sum = 0.0
        self._train_nce_token_count = 0
        self._eval_reasoning_loss_sum = 0.0
        self._eval_reasoning_token_count = 0
        self._eval_nce_loss_sum = 0.0
        self._eval_nce_token_count = 0
        super().__init__(*args, **kwargs)
        self._label_names = ["labels", "labels_multihot"]

    def _lm_token_masks(
        self, model: torch.nn.Module, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        shift_labels = labels[:, 1:].contiguous()
        valid_mask = shift_labels != CONCEPT_PAD_ID
        m = model.module if hasattr(model, "module") else model
        concept_ids = list(getattr(m, "concept_token_ids", set()) or [])
        eos_id = getattr(m, "concept_eos_token_id", None)
        bos_id = getattr(m, "concept_bos_token_id", None)

        nce_mask = torch.zeros_like(valid_mask, dtype=torch.bool)
        if concept_ids:
            concept_tensor = torch.tensor(
                concept_ids, dtype=shift_labels.dtype, device=shift_labels.device
            )
            nce_mask = torch.isin(shift_labels, concept_tensor)
        if eos_id is not None:
            nce_mask = nce_mask | (shift_labels == int(eos_id))
        # Bug 4 follow-up: <concept_bos> is now supervised (dataset.py). Treat
        # it as part of the structured concept output, not as reasoning text,
        # so it gets the same concept_loss_weight and is reported under
        # ``nce_loss`` rather than ``reasoning_loss``.
        if bos_id is not None:
            nce_mask = nce_mask | (shift_labels == int(bos_id))
        nce_mask = nce_mask & valid_mask
        reasoning_mask = valid_mask & (~nce_mask)
        return shift_labels, valid_mask, reasoning_mask, nce_mask

    def _masked_ce_sum(
        self,
        flat_logits: torch.Tensor,
        flat_labels: torch.Tensor,
        mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, int]:
        count = int(mask.sum().item())
        if count == 0:
            zero = flat_logits.sum() * 0.0
            return zero, 0
        loss_sum = F.cross_entropy(
            flat_logits[mask],
            flat_labels[mask],
            reduction="sum",
        )
        return loss_sum, count

    def _accumulate_split_losses(
        self,
        model,
        logits: torch.Tensor,
        labels: torch.Tensor,
        *,
        reason_sum: float = 0.0,
        reason_count: int = 0,
        nce_sum: float = 0.0,
        nce_count: int = 0,
    ) -> None:
        if logits is None or labels is None:
            return
        if logits.ndim != 3 or labels.ndim != 2 or logits.shape[1] < 2:
            return
        if reason_count == 0 and nce_count == 0:
            shift_logits = logits[:, :-1, :].detach().contiguous()
            shift_labels, valid_mask, reasoning_mask, nce_mask = self._lm_token_masks(
                model=model, labels=labels
            )
            if not bool(valid_mask.any()):
                return
            flat_logits = shift_logits.reshape(-1, shift_logits.size(-1))
            flat_labels = shift_labels.reshape(-1)
            with torch.no_grad():
                reason_sum_t, reason_count = self._masked_ce_sum(
                    flat_logits, flat_labels, reasoning_mask.reshape(-1)
                )
                nce_sum_t, nce_count = self._masked_ce_sum(
                    flat_logits, flat_labels, nce_mask.reshape(-1)
                )
            reason_sum = float(reason_sum_t.item())
            nce_sum = float(nce_sum_t.item())

        if model.training:
            self._train_nce_loss_sum += nce_sum
            self._train_nce_token_count += nce_count
            self._train_reasoning_loss_sum += reason_sum
            self._train_reasoning_token_count += reason_count
        else:
            self._eval_nce_loss_sum += nce_sum
            self._eval_nce_token_count += nce_count
            self._eval_reasoning_loss_sum += reason_sum
            self._eval_reasoning_token_count += reason_count

    def _weighted_lm_loss(
        self,
        model: torch.nn.Module,
        logits: torch.Tensor,
        labels: torch.Tensor,
        accumulate_splits: bool = False,
    ) -> torch.Tensor:
        if logits.ndim != 3 or labels.ndim != 2 or logits.shape[1] < 2:
            raise RuntimeError("Invalid logits/labels shape for weighted LM loss.")
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels, valid_mask, reasoning_mask, nce_mask = self._lm_token_masks(
            model=model, labels=labels
        )
        if not bool(valid_mask.any()):
            return shift_logits.sum() * 0.0

        flat_logits = shift_logits.reshape(-1, shift_logits.size(-1))
        flat_labels = shift_labels.reshape(-1)
        reason_flat = reasoning_mask.reshape(-1)
        nce_flat = nce_mask.reshape(-1)

        concept_w = float(self.concept_loss_weight)
        reason_sum, reason_count = self._masked_ce_sum(flat_logits, flat_labels, reason_flat)
        nce_sum, nce_count = self._masked_ce_sum(flat_logits, flat_labels, nce_flat)

        weighted_sum = reason_sum
        weighted_count = float(reason_count)
        if nce_count > 0:
            weighted_sum = weighted_sum + concept_w * nce_sum
            weighted_count += concept_w * float(nce_count)

        if accumulate_splits:
            self._accumulate_split_losses(
                model=model,
                logits=logits,
                labels=labels,
                reason_sum=float(reason_sum.detach().item()),
                reason_count=reason_count,
                nce_sum=float(nce_sum.detach().item()),
                nce_count=nce_count,
            )
        return weighted_sum / max(weighted_count, 1.0)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        if isinstance(outputs, dict):
            loss = outputs.get("loss", None)
            logits = outputs.get("logits", None)
        else:
            loss = getattr(outputs, "loss", None)
            logits = getattr(outputs, "logits", None)
        if loss is None:
            raise RuntimeError("Model did not return loss.")
        labels = inputs.get("labels", None)
        if labels is not None and logits is not None:
            if float(self.concept_loss_weight) != 1.0:
                loss = self._weighted_lm_loss(
                    model=model,
                    logits=logits,
                    labels=labels,
                    accumulate_splits=True,
                )
            else:
                self._accumulate_split_losses(model=model, logits=logits, labels=labels)
        return (loss, outputs) if return_outputs else loss

    def log(self, logs: Dict[str, float], start_time: Optional[float] = None) -> None:
        logs = dict(logs)
        if self._train_reasoning_token_count > 0:
            logs["reasoning_loss"] = self._train_reasoning_loss_sum / max(
                self._train_reasoning_token_count, 1
            )
            self._train_reasoning_loss_sum = 0.0
            self._train_reasoning_token_count = 0
        if self._train_nce_token_count > 0:
            logs["nce_loss"] = self._train_nce_loss_sum / max(self._train_nce_token_count, 1)
            self._train_nce_loss_sum = 0.0
            self._train_nce_token_count = 0
        if self._eval_reasoning_token_count > 0:
            logs["eval_reasoning_loss"] = self._eval_reasoning_loss_sum / max(
                self._eval_reasoning_token_count, 1
            )
            self._eval_reasoning_loss_sum = 0.0
            self._eval_reasoning_token_count = 0
        if self._eval_nce_token_count > 0:
            logs["eval_nce_loss"] = self._eval_nce_loss_sum / max(self._eval_nce_token_count, 1)
            self._eval_nce_loss_sum = 0.0
            self._eval_nce_token_count = 0
        super().log(logs, start_time=start_time)

    def prediction_step(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, Any],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Memory-efficient predict: forward without labels to avoid full-vocab CE."""
        inputs = self._prepare_inputs(inputs)
        labels = inputs.pop("labels", None)
        labels_multihot = inputs.pop("labels_multihot", None)
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs.get("logits")
        loss = None
        if prediction_loss_only:
            return loss, None, None
        if labels_multihot is not None:
            labels = (labels, labels_multihot)
        del outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return loss, logits, labels

    def create_optimizer(self):
        opt_model = self.model
        if self.optimizer is not None:
            return self.optimizer

        mult = float(self.backbone_lr_mult)
        base_lr = float(self.args.learning_rate)

        def is_backbone(n: str) -> bool:
            return n.startswith("qwen_vlm.")

        backbone_trainable = any(
            is_backbone(n) and p.requires_grad for n, p in opt_model.named_parameters()
        )
        if abs(mult - 1.0) < 1e-9 or not backbone_trainable:
            return super().create_optimizer()

        decay_parameters = self.get_decay_parameter_names(opt_model)
        bd = [p for n, p in opt_model.named_parameters()
              if is_backbone(n) and n in decay_parameters and p.requires_grad]
        bnd = [p for n, p in opt_model.named_parameters()
               if is_backbone(n) and n not in decay_parameters and p.requires_grad]
        hd = [p for n, p in opt_model.named_parameters()
              if not is_backbone(n) and n in decay_parameters and p.requires_grad]
        hnd = [p for n, p in opt_model.named_parameters()
               if not is_backbone(n) and n not in decay_parameters and p.requires_grad]

        optimizer_grouped_parameters = []
        if bd:
            optimizer_grouped_parameters.append(
                {"params": bd, "weight_decay": self.args.weight_decay, "lr": base_lr * mult})
        if bnd:
            optimizer_grouped_parameters.append(
                {"params": bnd, "weight_decay": 0.0, "lr": base_lr * mult})
        if hd:
            optimizer_grouped_parameters.append(
                {"params": hd, "weight_decay": self.args.weight_decay, "lr": base_lr})
        if hnd:
            optimizer_grouped_parameters.append(
                {"params": hnd, "weight_decay": 0.0, "lr": base_lr})

        if self.optimizer_cls_and_kwargs is not None:
            optimizer_cls, optimizer_kwargs = self.optimizer_cls_and_kwargs
        else:
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)

        optimizer_kwargs = dict(optimizer_kwargs)
        optimizer_kwargs.pop("lr", None)

        if is_optimizer_factory(optimizer_cls):
            self.optimizer = optimizer_cls()(opt_model, **optimizer_kwargs)
        else:
            if "params" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("params")
            if "model" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("model")
            if "optimizer_dict" in optimizer_kwargs:
                optimizer_grouped_parameters = optimizer_kwargs.pop("optimizer_dict")
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)

        if is_sagemaker_mp_enabled():
            import smdistributed.modelparallel.torch as smp
            self.optimizer = smp.DistributedOptimizer(self.optimizer)

        return self.optimizer

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        if self.sanitize_non_finite_grads:
            cleaned_params = 0
            cleaned_values = 0
            for _, param in model.named_parameters():
                grad = param.grad
                if grad is None:
                    continue
                finite = torch.isfinite(grad)
                if bool(finite.all()):
                    continue
                cleaned_params += 1
                cleaned_values += int((~finite).sum().item())
                grad.data = torch.where(finite, grad, torch.zeros_like(grad))
            if cleaned_params > 0:
                print(
                    f"[GradSanitize] global_step={self.state.global_step}, "
                    f"cleaned_params={cleaned_params}, cleaned_values={cleaned_values}"
                )
        return loss


# ─────────────────── Metrics (token decode → set F1) ──────────


# Moved to proposition_model.eval_utils (_decode_concept_logits_to_multihot); see top-of-file imports.
# Moved to proposition_model.eval_utils (_calc_set_metrics); see top-of-file imports.
# Moved to proposition_model.eval_utils (build_compute_metrics); see top-of-file imports.
# Moved to proposition_model.eval_utils (_preprocess_logits_for_metrics); see top-of-file imports.
# Moved to proposition_model.eval_utils (_select_topk_props_by_template); see top-of-file imports.
# Moved to proposition_model.eval_utils (_parse_split_ratio); see top-of-file imports.
# Moved to proposition_model.eval_utils (_init_concept_token_embeddings_from_text); see top-of-file imports.
# Moved to proposition_model.eval_utils (_resolve_split_paths); see top-of-file imports.
# Moved to proposition_model.eval_utils (_ACTION_TEMPLATE_PATTERNS / _infer_action_template_from_question (constants)); see top-of-file imports.
# Moved to proposition_model.eval_utils (_infer_action_template_from_question); see top-of-file imports.
# Moved to proposition_model.eval_utils (_extract_step_by_step_reasoning); see top-of-file imports.
# Moved to proposition_model.eval_utils (_load_train_samples); see top-of-file imports.
def _print_train_sample_preview(
    samples: List[Dict[str, Any]],
    local_prop_id_to_name: Dict[int, str],
    max_samples: int = 3,
) -> None:
    """Print a compact preview of the first training samples."""
    n = min(max_samples, len(samples))
    print(f"[TrainPreview] showing first {n} samples (total={len(samples)})")
    for i in range(n):
        s = samples[i] if isinstance(samples[i], dict) else {}
        sid = str(s.get("sample_id", ""))
        template = str(s.get("question_template", ""))
        qid = s.get("question_template_id", "")
        images = s.get("images", [])
        image_count = len(images) if isinstance(images, list) else 0
        props = s.get("target_prop_ids", [])
        prop_ids: List[int] = [int(x) for x in props if isinstance(x, int)]
        prop_names = [local_prop_id_to_name.get(pid, f"prop_{pid}") for pid in prop_ids[:8]]
        reasoning = str(s.get("target_reasoning_text", "")).strip().replace("\n", " ")
        if len(reasoning) > 180:
            reasoning = reasoning[:180] + " ..."
        custom_prompt = str(s.get("custom_prompt_text", "")).strip().replace("\n", " ")
        if len(custom_prompt) > 140:
            custom_prompt = custom_prompt[:140] + " ..."
        print(
            f"[TrainPreview#{i}] sample_id={sid} template={template} template_id={qid} "
            f"images={image_count} target_props={len(prop_ids)}"
        )
        if prop_names:
            print(f"[TrainPreview#{i}] prop_examples={prop_names}")
        if custom_prompt:
            print(f"[TrainPreview#{i}] custom_prompt={custom_prompt}")
        if reasoning:
            print(f"[TrainPreview#{i}] reasoning={reasoning}")


# Moved to proposition_model.eval_utils (_build_mixed_train_records); see top-of-file imports.
def _get_training_arg(args: TrainingArguments, *names: str, default: Any = None) -> Any:
    for n in names:
        if hasattr(args, n):
            return getattr(args, n)
    return default


def _set_training_arg(args: TrainingArguments, value: Any, *names: str) -> None:
    for n in names:
        if hasattr(args, n):
            setattr(args, n, value)
            return


def _strategy_to_name(value: Any) -> str:
    if hasattr(value, "value"):
        return str(getattr(value, "value")).lower()
    text = str(value).strip().lower()
    if "." in text:
        text = text.split(".")[-1]
    return text


def _levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(
                prev[j] + 1,      # delete
                cur[j - 1] + 1,   # insert
                prev[j - 1] + cost,  # replace
            )
        prev = cur
    return prev[-1]


def _canonical_prop_string(prop_names: List[str]) -> str:
    return "|".join(sorted(set(prop_names)))


# Moved to proposition_model.eval_utils (_load_checkpoint_state_dict); see top-of-file imports.
# Moved to proposition_model.eval_utils (_load_model_from_checkpoint); see top-of-file imports.
def _load_full_rules_kb(kb_dir: str) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, str]]:
    kb_path = Path(kb_dir)
    if not kb_path.exists():
        raise FileNotFoundError(f"kb_dir not found: {kb_dir}")
    rules_by_template: Dict[str, List[Dict[str, Any]]] = {}
    split_by_template: Dict[str, str] = {}
    for f in kb_path.glob("*_rules.json"):
        template = f.stem.replace("_rules", "")
        data = json.loads(f.read_text(encoding="utf-8"))
        canonical = data.get("canonical_rules", [])
        if isinstance(canonical, list):
            rules_by_template[template] = canonical
            split_by_template[template] = str(data.get("split", "")).strip().lower()
    if not rules_by_template:
        raise RuntimeError(f"No *_rules.json found in {kb_dir}")
    return rules_by_template, split_by_template


def _build_rule_indexes(rules_by_template, train_ids, allowed_scene_names_by_template):
    # Gold lookup may see evaluation annotations. Candidate matching never does.
    gold_by_sample = {}
    gold_by_rule = {}
    candidates = {}
    for template, rules in rules_by_template.items():
        for rule in rules:
            decision = rule["then"]
            gold_by_rule[template, rule["rule_id"]] = decision
            for sid in rule["source_samples"]:
                gold_by_sample.setdefault((sid, template), decision)
        allowed = allowed_scene_names_by_template.get(template, set())
        candidates[template] = []
        for rule in train_rules(rules, train_ids):
            props = set(rule["if"]) & allowed
            if props:
                candidates[template].append({
                    "if_set": props,
                    "if_str": _canonical_prop_string(list(props)),
                    "then": rule["then"],
                    "support": rule["support"],
                })
    return gold_by_sample, candidates, gold_by_rule


def _predict_decision_from_props(
    predicted_prop_names: List[str],
    template: str,
    template_rules_index: Dict[str, List[Dict[str, Any]]],
) -> Tuple[str, bool, int]:
    """Match against training candidates without consulting the query's source ID."""
    rules = template_rules_index.get(template, [])
    if not rules or not predicted_prop_names:
        return "", False, -1
    pred_set = set(predicted_prop_names)
    # exact match: if antecedent set exactly equals predicted set
    exact = [r for r in rules if r["if_set"] == pred_set]
    if exact:
        best = sorted(exact, key=lambda r: r.get("support", 0), reverse=True)[0]
        return str(best.get("then", "")), False, 0
    pred_str = _canonical_prop_string(predicted_prop_names)
    best_rule = None
    best_dist = 10**9
    best_support = -1
    for r in rules:
        dist = _levenshtein_distance(pred_str, str(r.get("if_str", "")))
        support = int(r.get("support", 0))
        if dist < best_dist or (dist == best_dist and support > best_support):
            best_dist = dist
            best_support = support
            best_rule = r
    if best_rule is None:
        return "", True, -1
    return str(best_rule.get("then", "")), True, int(best_dist)


# Moved to proposition_model.eval_utils (_local_ids_to_prop_names); see top-of-file imports.
def _build_sample_output_rows(
    dataset: PropositionDataset,
    reasoning_texts: List[str],
    pred_prop_names: List[List[str]],
    local_prop_id_to_name: Dict[int, str],
    count: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n = min(count, len(dataset.samples), len(reasoning_texts), len(pred_prop_names))
    for i in range(n):
        sample = dataset.samples[i]
        gt_local = sorted(dataset.get_selected_target_prop_ids(sample))
        rows.append(
            {
                "index": i,
                "sample_id": str(sample.get("sample_id", "")),
                "question_template": str(sample.get("question_template", "")),
                "predicted_reasoning": reasoning_texts[i],
                "predicted_concepts": pred_prop_names[i],
                "gt_concepts": [
                    local_prop_id_to_name.get(lid, f"concept_{lid}") for lid in gt_local
                ],
            }
        )
    return rows


@torch.no_grad()
# Moved to proposition_model.eval_utils (_constrained_decode_prop_sets); see top-of-file imports.
def _compute_terminal_decision_accuracy(
    model: PropositionActivationModel,
    test_ds: PropositionDataset,
    local_prop_id_to_name: Dict[int, str],
    tokenizer: Any,
    rules_by_template: Dict[str, List[Dict[str, Any]]],
    train_ids: Set[str],
    allowed_scene_names_by_template: Dict[str, Set[str]],
    batch_size: int,
    reasoning_max_new_tokens: int,
    max_new_tokens: int,
) -> Dict[str, Any]:
    sample_template_to_then, template_rules_index, rule_id_to_then = _build_rule_indexes(
        rules_by_template, train_ids, allowed_scene_names_by_template,
    )
    decode_t0 = time.perf_counter()
    pred_reasoning_per_sample, pred_prop_names_per_sample = _constrained_decode_prop_sets(
        model=model,
        dataset=test_ds,
        batch_size=batch_size,
        local_prop_id_to_name=local_prop_id_to_name,
        tokenizer=tokenizer,
        reasoning_max_new_tokens=reasoning_max_new_tokens,
        max_new_tokens=max_new_tokens,
    )
    decode_elapsed = time.perf_counter() - decode_t0
    print(f"[DecisionDecode] finished in {decode_elapsed:.2f}s")
    total = 0
    correct = 0
    fuzzy_used = 0
    fuzzy_correct = 0
    no_gt = 0
    no_pred = 0
    edit_dists: List[int] = []
    debug_rows: List[Dict[str, Any]] = []
    match_t0 = time.perf_counter()
    samples_iter = tqdm(
        enumerate(test_ds.samples),
        total=len(test_ds.samples),
        desc="[DecisionMatch] retrieving",
        dynamic_ncols=True,
    )
    for i, sample in samples_iter:
        sid = str(sample.get("sample_id", ""))
        template = str(sample.get("question_template", ""))
        gt_decision = ""
        src_rule_ids = sample.get("source_rule_ids", [])
        if isinstance(src_rule_ids, list) and src_rule_ids:
            # Majority vote over source rules; fallback first.
            votes: Dict[str, int] = {}
            for rid in src_rule_ids:
                then = rule_id_to_then.get((template, str(rid)), "")
                if then:
                    votes[then] = votes.get(then, 0) + 1
            if votes:
                gt_decision = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        if not gt_decision:
            gt_decision = sample_template_to_then.get((sid, template), "")
        if not gt_decision:
            no_gt += 1
            continue
        pred_props_raw = pred_prop_names_per_sample[i] if i < len(pred_prop_names_per_sample) else []
        allowed_scene_names = allowed_scene_names_by_template.get(template, set())
        pred_props = [p for p in pred_props_raw if (not allowed_scene_names or p in allowed_scene_names)]
        if not pred_props:
            no_pred += 1
        pred_decision, used_fuzzy, dist = _predict_decision_from_props(
            predicted_prop_names=pred_props,
            template=template,
            template_rules_index=template_rules_index,
        )
        total += 1
        hit = pred_decision == gt_decision and bool(pred_decision)
        if hit:
            correct += 1
        if used_fuzzy:
            fuzzy_used += 1
            if hit:
                fuzzy_correct += 1
            if dist >= 0:
                edit_dists.append(int(dist))
        if len(debug_rows) < 50:
            debug_rows.append(
                {
                    "sample_id": sid,
                    "template": template,
                    "gt_decision": gt_decision,
                    "pred_decision": pred_decision,
                    "used_fuzzy": used_fuzzy,
                    "edit_distance": dist,
                    "predicted_reasoning": pred_reasoning_per_sample[i] if i < len(pred_reasoning_per_sample) else "",
                    "predicted_props_raw": pred_props_raw,
                    "predicted_props": pred_props,
                }
            )
        if (i + 1) % 200 == 0 or (i + 1) == len(test_ds.samples):
            running_acc = float(correct / max(total, 1))
            samples_iter.set_postfix(acc=f"{running_acc:.3f}", total=total, refresh=False)
    match_elapsed = time.perf_counter() - match_t0
    print(f"[DecisionMatch] finished in {match_elapsed:.2f}s")
    return {
        "terminal_decision_accuracy": float(correct / max(total, 1)),
        "decision_eval_samples": int(total),
        "decision_correct": int(correct),
        "fuzzy_triggered_samples": int(fuzzy_used),
        "fuzzy_triggered_accuracy": float(fuzzy_correct / max(fuzzy_used, 1)),
        "avg_fuzzy_edit_distance": float(np.mean(edit_dists)) if edit_dists else 0.0,
        "no_gt_decision_samples": int(no_gt),
        "no_pred_prop_samples": int(no_pred),
        "debug_examples": debug_rows,
        "pred_reasoning_texts": pred_reasoning_per_sample,
        "pred_prop_names": pred_prop_names_per_sample,
    }


# ─────────────────── Main ────────────────────────────────────


def main() -> None:
    parser = HfArgumentParser((ModelArguments, DataArguments, ForgeTrainingArguments))
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    training_args.remove_unused_columns = False
    if torch.cuda.is_available():
        if torch.cuda.is_bf16_supported():
            training_args.bf16 = True
            training_args.fp16 = False
        else:
            print("[WARN] CUDA bf16 not supported on this device; keeping existing precision flags.")
    if getattr(training_args, "max_grad_norm", None) is None or float(training_args.max_grad_norm) <= 0:
        training_args.max_grad_norm = 1.0
    output_dir = Path(training_args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args.output_dir = str(output_dir)

    logging_dir_raw = getattr(training_args, "logging_dir", None)
    if logging_dir_raw:
        logging_dir = Path(logging_dir_raw).resolve()
    else:
        logging_dir = output_dir / "runs"
    logging_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(training_args, "logging_dir"):
        training_args.logging_dir = str(logging_dir)
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(logging_dir)

    tb_logdir_candidates = _tensorboard_logdir_candidates(training_args, output_dir)
    _ensure_tb_logdirs(tb_logdir_candidates)

    if not data_args.image_root:
        raise ValueError("`--image_root` is required and should point to nuScenes data root.")
    if not Path(data_args.image_root).exists():
        raise FileNotFoundError(f"image_root not found: {data_args.image_root}")

    if model_args.qwen_model and not model_args.qwen_model.startswith("Qwen/"):
        qwen_path = Path(model_args.qwen_model)
        if not qwen_path.exists():
            raise FileNotFoundError(
                f"qwen model path not found: {model_args.qwen_model}. "
                "Use local checkpoint path or a valid HuggingFace model id."
            )

    # ── Data split ──
    train_data_path, val_data_path, test_data_path = _resolve_split_paths(data_args)

    # ── Vocab / top-k label space ──
    with open(data_args.prop_vocab, "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
    selected_global_prop_ids, template_selected_global_prop_ids = _select_topk_props_by_template(
        train_data_path=train_data_path,
        top_k_per_template=model_args.top_k_per_template,
    )
    n_props = len(selected_global_prop_ids)
    print(
        f"[LabelSpace] top_k_per_template={model_args.top_k_per_template}, "
        f"selected_props={n_props}, concept_vocab_size={n_props + 2}"
    )

    # ── Model ──
    if model_args.resume_from:
        print(f"Loading model config from {model_args.resume_from}")
        config = PropositionActivationConfig.from_pretrained(model_args.resume_from)
        model = PropositionActivationModel(config)
    else:
        config = PropositionActivationConfig(
            qwen_model_name=model_args.qwen_model,
            n_props=n_props,
            label_smoothing=model_args.label_smoothing,
        )
        model = PropositionActivationModel(config)

    if model_args.use_lora and not model_args.freeze_qwen_lm:
        print("[LoRA] Forcing freeze_qwen_lm=True to avoid full-parameter finetuning.")
        model_args.freeze_qwen_lm = True

    if model_args.init_from_qwen:
        model.init_vision_tower(
            device=(f"cuda:{os.environ['LOCAL_RANK']}" if "LOCAL_RANK" in os.environ
                    and torch.cuda.is_available() and model_args.qwen_init_device != "cpu"
                    else model_args.qwen_init_device),
            freeze=model_args.freeze_qwen_vision,
            freeze_lm=model_args.freeze_qwen_lm,
        )
    else:
        print("[INFO] Skipping Qwen init (--init_from_qwen not set).")

    # ── Multimodal processor ──
    processor = _get_processor(config.qwen_model_name)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("Processor has no tokenizer; native autoregressive NCP requires tokenizer.")
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
        print(f"[Tokenizer] padding_side={tokenizer.padding_side} (required for batched generation)")
    global_prop_id_to_name = {
        int(p.get("id", idx)): str(p.get("name", f"prop_{idx}"))
        for idx, p in enumerate(vocab_data.get("propositions", []))
        if isinstance(p, dict)
    }
    global_prop_id_to_type = {
        int(p.get("id", idx)): str(p.get("type", "")).strip()
        for idx, p in enumerate(vocab_data.get("propositions", []))
        if isinstance(p, dict)
    }
    local_prop_id_to_name = {
        local_id: global_prop_id_to_name.get(global_id, f"prop_{global_id}")
        for local_id, global_id in enumerate(selected_global_prop_ids)
    }
    allowed_scene_names_by_template: Dict[str, Set[str]] = {}
    for template, gids in template_selected_global_prop_ids.items():
        scene_names: Set[str] = set()
        for gid in gids:
            if global_prop_id_to_type.get(int(gid), "") != "scene":
                continue
            name = global_prop_id_to_name.get(int(gid), "")
            if name:
                scene_names.add(name)
        allowed_scene_names_by_template[str(template)] = scene_names
    base_vocab_size = len(tokenizer)
    concept_bos_token = "<concept_bos>"
    concept_eos_token = "<concept_eos>"
    concept_tokens = [f"<concept_{i}>" for i in range(n_props)]
    num_added = tokenizer.add_special_tokens(
        {"additional_special_tokens": [concept_bos_token, concept_eos_token] + concept_tokens}
    )
    print(f"[Tokenizer] added special tokens: {num_added}")
    concept_bos_token_id = int(tokenizer.convert_tokens_to_ids(concept_bos_token))
    concept_eos_token_id = int(tokenizer.convert_tokens_to_ids(concept_eos_token))
    concept_token_ids: Dict[int, int] = {
        i: int(tokenizer.convert_tokens_to_ids(tok)) for i, tok in enumerate(concept_tokens)
    }
    print(
        "[Tokenizer] concept ids: "
        f"bos={concept_bos_token_id}, eos={concept_eos_token_id}, "
        f"first={concept_token_ids.get(0, -1)}, last={concept_token_ids.get(max(n_props - 1, 0), -1)}"
    )
    token_to_local_prop_id = {tid: lid for lid, tid in concept_token_ids.items()}
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    model.resize_concept_token_embeddings(len(tokenizer))
    _init_concept_token_embeddings_from_text(
        model=model,
        tokenizer=tokenizer,
        concept_bos_token_id=concept_bos_token_id,
        concept_eos_token_id=concept_eos_token_id,
        concept_token_ids=concept_token_ids,
        local_prop_id_to_name=local_prop_id_to_name,
        base_vocab_size=base_vocab_size,
    )
    if model_args.freeze_qwen_lm:
        model.enable_embedding_finetune()
    if model_args.use_lora:
        lora_targets = [s.strip() for s in str(model_args.lora_target_modules).split(",") if s.strip()]
        lora_modules_to_save = [s.strip() for s in str(model_args.lora_modules_to_save).split(",") if s.strip()]
        model.enable_lora(
            r=int(model_args.lora_r),
            alpha=int(model_args.lora_alpha),
            dropout=float(model_args.lora_dropout),
            target_modules=lora_targets,
            bias=str(model_args.lora_bias),
            modules_to_save=lora_modules_to_save,
        )
    if model_args.lora_adapter_dir:
        model.load_lora_adapter(
            adapter_dir=model_args.lora_adapter_dir,
            is_trainable=bool(model_args.use_lora),
        )
    if model_args.resume_from:
        _load_model_from_checkpoint(model, model_args.resume_from)
    model.set_concept_decoding_config(
        concept_bos_token_id=concept_bos_token_id,
        concept_eos_token_id=concept_eos_token_id,
        concept_pad_token_id=pad_token_id,
        concept_token_ids=concept_token_ids,
    )
    map_path = Path(training_args.output_dir) / "concept_token_map.json"
    if training_args.should_save:
        with open(map_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "concept_bos_token": concept_bos_token,
                    "concept_bos_token_id": concept_bos_token_id,
                    "concept_eos_token": concept_eos_token,
                    "concept_eos_token_id": concept_eos_token_id,
                    "concept_token_ids": concept_token_ids,
                    "local_prop_id_to_name": local_prop_id_to_name,
                    "selected_global_prop_ids": selected_global_prop_ids,
                    "template_selected_global_prop_ids": template_selected_global_prop_ids,
                    "tile": [data_args.per_view_width, data_args.per_view_height],
                    "prompt_concept_examples_k": data_args.prompt_concept_examples_k,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"[Tokenizer] concept token map saved: {map_path}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    bb_n = sum(
        p.numel() for n, p in model.named_parameters() if n.startswith("qwen_vlm.") and p.requires_grad
    )
    head_n = sum(
        p.numel() for n, p in model.named_parameters() if not n.startswith("qwen_vlm.") and p.requires_grad
    )
    print(
        f"Parameters: trainable={trainable:,}  total={total:,}  "
        f"(qwen_vlm={bb_n:,}, head={head_n:,})"
    )

    # ── Datasets ──
    ds_kwargs = dict(
        image_root=data_args.image_root,
        processor=processor,
        num_props=n_props,
        selected_global_prop_ids=selected_global_prop_ids,
        template_selected_global_prop_ids=template_selected_global_prop_ids,
        local_prop_id_to_name=local_prop_id_to_name,
        ego_state_file=data_args.ego_state_file or None,
        composite_view_width=data_args.per_view_width,
        composite_view_height=data_args.per_view_height,
        per_view_width=data_args.per_view_width,
        per_view_height=data_args.per_view_height,
        prompt_max_length=data_args.prompt_max_length,
        prompt_concept_examples_k=data_args.prompt_concept_examples_k,
        concept_token_ids=concept_token_ids,
        concept_bos_token_id=concept_bos_token_id,
        concept_eos_token_id=concept_eos_token_id,
        text_pad_token_id=pad_token_id,
    )
    train_records_override: Optional[List[Dict[str, Any]]] = None
    val_records_override: Optional[List[Dict[str, Any]]] = None
    test_records_override: Optional[List[Dict[str, Any]]] = None
    if data_args.mix_with_drivelmm:
        drivelmm_path = Path(data_args.drivelmm_train_data)
        if not drivelmm_path.is_absolute():
            drivelmm_path = PROJECT_ROOT / drivelmm_path
        if not drivelmm_path.exists():
            raise FileNotFoundError(f"DriveLMM train data not found: {drivelmm_path}")
        kb_train_samples = _load_train_samples(train_data_path)
        train_records_override = _build_mixed_train_records(
            drivelmm_train_data=str(drivelmm_path),
            kb_train_samples=kb_train_samples,
            include_non_action=True,
        )
        kb_val_samples = _load_train_samples(val_data_path)
        val_records_override = _build_mixed_train_records(
            drivelmm_train_data=str(drivelmm_path),
            kb_train_samples=kb_val_samples,
            include_non_action=False,
        )
        # Test eval must mirror val: action-only records carrying
        # target_reasoning_text. Without this override the test split JSON has
        # no reasoning field, so dataset.__getitem__ skips the reasoning prefix
        # and teacher-forcing input distribution diverges from training (Bug 1).
        kb_test_samples = _load_train_samples(test_data_path)
        test_records_override = _build_mixed_train_records(
            drivelmm_train_data=str(drivelmm_path),
            kb_train_samples=kb_test_samples,
            include_non_action=False,
        )
    train_ds = PropositionDataset(
        data_file=train_data_path,
        data_records=train_records_override,
        **ds_kwargs,
    )
    _print_train_sample_preview(
        samples=train_ds.samples,
        local_prop_id_to_name=local_prop_id_to_name,
        max_samples=3,
    )
    val_ds = PropositionDataset(
        data_file=val_data_path,
        data_records=val_records_override,
        **ds_kwargs,
    )
    test_ds = PropositionDataset(
        data_file=test_data_path,
        data_records=test_records_override,
        **ds_kwargs,
    )

    # ── Eval / save strategy ──
    training_args.do_eval = True
    eval_strategy_raw = _get_training_arg(
        training_args, "eval_strategy", "evaluation_strategy", default="no"
    )
    eval_strategy = _strategy_to_name(eval_strategy_raw)
    if eval_strategy == "no":
        _set_training_arg(training_args, "epoch", "eval_strategy", "evaluation_strategy")
        eval_strategy = "epoch"
    save_strategy = _strategy_to_name(_get_training_arg(training_args, "save_strategy", default="steps"))
    if save_strategy != eval_strategy:
        _set_training_arg(training_args, eval_strategy, "save_strategy")
    if eval_strategy == "steps" and not getattr(training_args, "save_steps", None):
        training_args.save_steps = max(1, int(getattr(training_args, "eval_steps", 1)))
    training_args.load_best_model_at_end = True
    training_args.metric_for_best_model = "eval_macro_f1"
    training_args.greater_is_better = True

    print(
        "[TrainConfig] "
        f"eval_strategy={eval_strategy}, "
        f"max_grad_norm={training_args.max_grad_norm}, "
        f"bf16={getattr(training_args, 'bf16', False)}, "
        f"label_smoothing={config.label_smoothing}, "
        f"freeze_qwen_lm={model_args.freeze_qwen_lm}, "
        f"freeze_qwen_vision={model_args.freeze_qwen_vision}, "
        f"use_lora={model_args.use_lora}, "
        f"concept_loss_weight={model_args.concept_loss_weight}, "
        f"image_resize={data_args.per_view_width}x{data_args.per_view_height}"
    )

    # ── Trainer ──
    trainer = PropositionTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn,
        backbone_lr_mult=model_args.backbone_lr_mult,
        concept_loss_weight=model_args.concept_loss_weight,
        num_props=n_props,
        debug_nan_grad=model_args.debug_nan_grad,
        debug_nan_topk=model_args.debug_nan_topk,
        sanitize_non_finite_grads=model_args.sanitize_non_finite_grads,
        preprocess_logits_for_metrics=_preprocess_logits_for_metrics,
        compute_metrics=build_compute_metrics(
            num_props=n_props,
            concept_eos_token_id=concept_eos_token_id,
            token_to_local_prop_id=token_to_local_prop_id,
        )
        if val_ds
        else None,
    )
    trainer.callback_handler.callbacks.insert(
        0, EnsureTensorBoardLogdirCallback(tb_logdir_candidates)
    )

    # ── Train ──
    trainer.train(resume_from_checkpoint=model_args.resume_from or None)

    # ── Test ──
    test_results = trainer.predict(test_ds, metric_key_prefix="test")
    test_metrics = test_results.metrics
    retrieval_kb_dir = data_args.kb_dir
    rules_by_template, rules_split_by_template = _load_full_rules_kb(retrieval_kb_dir)
    train_ids = {row["sample_id"] for row in _load_train_samples(train_data_path)}
    print(f"[RuleRetrieval] Restricting candidates to {len(train_ids)} training IDs.")
    decision_batch_size = max(1, int(getattr(training_args, "per_device_eval_batch_size", 4)))
    print(
        f"[DecisionDecode] batched inference enabled, per_device_eval_batch_size={decision_batch_size}, "
        f"reasoning_max_new_tokens={model_args.constrained_reasoning_max_new_tokens}"
    )
    decision_metrics = _compute_terminal_decision_accuracy(
        model=model,
        test_ds=test_ds,
        local_prop_id_to_name=local_prop_id_to_name,
        tokenizer=tokenizer,
        rules_by_template=rules_by_template,
        train_ids=train_ids,
        allowed_scene_names_by_template=allowed_scene_names_by_template,
        batch_size=decision_batch_size,
        reasoning_max_new_tokens=int(model_args.constrained_reasoning_max_new_tokens),
        max_new_tokens=int(model_args.constrained_max_new_tokens),
    )
    sample_outputs_count = max(0, int(data_args.sample_outputs_count))
    sample_outputs_path = data_args.sample_outputs_json.strip()
    if not sample_outputs_path:
        sample_outputs_path = str(Path(training_args.output_dir) / "sample_outputs.json")
    if sample_outputs_count > 0 and training_args.should_save:
        sample_rows = _build_sample_output_rows(
            dataset=test_ds,
            reasoning_texts=list(decision_metrics.get("pred_reasoning_texts", [])),
            pred_prop_names=list(decision_metrics.get("pred_prop_names", [])),
            local_prop_id_to_name=local_prop_id_to_name,
            count=sample_outputs_count,
        )
        with open(sample_outputs_path, "w", encoding="utf-8") as f:
            json.dump(sample_rows, f, ensure_ascii=False, indent=2)
        print(f"[SampleOutputs] saved {len(sample_rows)} samples to {sample_outputs_path}")
        decision_metrics.pop("pred_reasoning_texts", None)
        decision_metrics.pop("pred_prop_names", None)
    test_summary = {
        "test_macro_precision": float(test_metrics.get("test_macro_precision", 0.0)),
        "test_macro_recall": float(test_metrics.get("test_macro_recall", 0.0)),
        "test_macro_f1": float(test_metrics.get("test_macro_f1", 0.0)),
        "test_exact_match": float(test_metrics.get("test_exact_match", 0.0)),
        "test_terminal_decision_accuracy": float(decision_metrics.get("terminal_decision_accuracy", 0.0)),
        "test_fuzzy_triggered_samples": int(decision_metrics.get("fuzzy_triggered_samples", 0)),
        "test_fuzzy_avg_edit_distance": float(decision_metrics.get("avg_fuzzy_edit_distance", 0.0)),
    }
    print(json.dumps({"best_model_test_metrics": test_summary}, ensure_ascii=False, indent=2))

    metrics_output = data_args.test_metrics_output
    if not metrics_output:
        metrics_output = str(Path(training_args.output_dir) / "test_metrics.json")
    if training_args.should_save:
        with open(metrics_output, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "train_data": train_data_path,
                    "val_data": val_data_path,
                    "test_data": test_data_path,
                    "retrieval_scope": "training_ids_only",
                    "rule_retrieval_kb_dir": retrieval_kb_dir,
                    "rule_retrieval_template_splits": rules_split_by_template,
                    "metric_for_best_model": training_args.metric_for_best_model,
                    "best_model_test_metrics": test_summary,
                    "full_test_metrics": test_metrics,
                    "decision_metrics": decision_metrics,
                    "sample_outputs_path": sample_outputs_path if sample_outputs_count > 0 else "",
                    "sample_outputs_count": sample_outputs_count,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"Test metrics saved to {metrics_output}")

    should_save_model = float(getattr(training_args, "num_train_epochs", 0.0)) > 0.0
    if should_save_model:
        trainer.save_model()
        if model_args.use_lora:
            lora_out = Path(training_args.output_dir) / "lora_adapter"
            saved = model.save_lora_adapter(str(lora_out))
            if saved:
                print(f"[LoRA] adapter saved to: {saved}")
        print(f"Model saved to {training_args.output_dir}")
    else:
        print("[INFO] Skip save_model for eval-only run (num_train_epochs <= 0).")


# Note: _get_processor and _FallbackImageProcessor were moved to
# proposition_model.eval_utils so test.py can use them without importing
# train.py. They are re-imported at the top of this file under their
# original private names for backward compatibility.


if __name__ == "__main__":
    main()
