#!/usr/bin/env python3
"""Shared evaluation utilities (decoupled from train.py).

This module collects every helper that both training and standalone testing
need: processor loading, label-space selection, concept-token embedding init,
checkpoint restore (with the lm_head consistency fix), DriveLMM-mixed record
building, and metric utilities. ``test.py`` consumes these helpers directly,
without importing from ``train.py``.
"""
from __future__ import annotations

import gc
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import Trainer

from proposition_model.dataset import CONCEPT_PAD_ID, collate_fn
from proposition_model.dataset_v2 import PropositionDatasetV2 as PropositionDataset
from proposition_model.model import PropositionActivationModel


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ════════════════════ Data arguments (eval-side) ═════════════════════


@dataclass
class EvalDataArguments:
    """Subset of training DataArguments needed for evaluation paths."""

    train_data: str = field(default="proposition_model/train_data.json")
    val_data: str = field(default="")
    test_data: str = field(default="")
    prop_vocab: str = field(default="proposition_model/prop_vocab.json")
    image_root: str = field(default="/path/to/nuscenes")
    split_ratio: str = field(default="7:1:2")
    split_seed: int = field(default=42)
    split_output_dir: str = field(default="proposition_model/splits")
    kb_dir: str = field(default="driving_knowledge_pipeline/knowledge_bases")
    per_view_width: int = field(default=384)
    per_view_height: int = field(default=216)
    prompt_max_length: int = field(default=64)
    prompt_concept_examples_k: int = field(default=64)
    drivelmm_train_data: str = field(default="drivelmmo1/DriveLMMo1_TRAIN.json")
    mix_with_drivelmm: bool = field(default=True)


# ════════════════════ Processor loading ═════════════════════════════


def get_processor(model_name: str):
    """Load a multimodal processor with sensible fallbacks."""
    try:
        from modelscope import AutoProcessor as MsAutoProcessor
        return MsAutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e:
        print(f"[WARN] Could not load ModelScope processor ({e}); trying Transformers.")

    try:
        from transformers import AutoProcessor
        return AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    except Exception as e:
        print(f"[WARN] Could not load Qwen processor ({e}); using fallback image processor.")
        return _FallbackImageProcessor()


class _FallbackImageProcessor:
    """Minimal processor fallback for dry-run / CPU smoke evaluation."""

    def __init__(self, image_size: int = 224) -> None:
        self.image_size = image_size

    def __call__(self, text=None, images=None, return_tensors="pt", **kwargs):
        if images is None:
            images = []
        if text is None:
            text = ["" for _ in images]
        if isinstance(text, str):
            text = [text]

        tensors = []
        for img in images:
            arr = np.asarray(img, dtype=np.float32) / 255.0
            t = torch.from_numpy(arr).permute(2, 0, 1)
            t = F.interpolate(
                t.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            tensors.append(t)
        pixel_values = torch.stack(tensors, dim=0)
        image_grid_thw = torch.tensor(
            [[1, self.image_size // 14, self.image_size // 14] for _ in tensors],
            dtype=torch.long,
        )
        max_length = kwargs.get("max_length", 64)
        bsz = len(text)
        input_ids = torch.zeros((bsz, max_length), dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_length), dtype=torch.long)
        mm_token_type_ids = torch.zeros((bsz, max_length), dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "mm_token_type_ids": mm_token_type_ids,
            "pixel_values": pixel_values,
            "image_grid_thw": image_grid_thw,
        }


# ════════════════════ Label-space selection ═════════════════════════


def select_topk_props_by_template(
    train_data_path: str,
    top_k_per_template: int,
) -> Tuple[List[int], Dict[str, List[int]]]:
    if top_k_per_template <= 0:
        raise ValueError("top_k_per_template must be > 0")
    with open(train_data_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload.get("samples", [])
    if not isinstance(samples, list):
        raise ValueError(f"Invalid samples in {train_data_path}")

    counts_by_template: Dict[str, Dict[int, int]] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        template = str(sample.get("question_template", "unknown"))
        tpl_counts = counts_by_template.setdefault(template, {})
        for pid in sample.get("target_prop_ids", []):
            if isinstance(pid, int):
                tpl_counts[pid] = tpl_counts.get(pid, 0) + 1

    ordered_templates = sorted(counts_by_template.keys())
    template_selected: Dict[str, List[int]] = {}
    selected_union: List[int] = []
    selected_set: set[int] = set()
    for template in ordered_templates:
        ranked = sorted(
            counts_by_template[template].items(),
            key=lambda kv: (-kv[1], kv[0]),
        )
        top_ids = [pid for pid, _ in ranked[:top_k_per_template]]
        template_selected[template] = top_ids
        for pid in top_ids:
            if pid not in selected_set:
                selected_union.append(pid)
                selected_set.add(pid)
    return selected_union, template_selected


# ════════════════════ Split file resolution ═════════════════════════


from proposition_model.scene_data import (
    parse_split_ratio, resolve_split_paths, infer_action_template_from_question,
    extract_step_by_step_reasoning, load_train_samples, build_mixed_train_records,
)


def init_concept_token_embeddings_from_text(
    model: PropositionActivationModel,
    tokenizer: Any,
    concept_bos_token_id: int,
    concept_eos_token_id: int,
    concept_token_ids: Dict[int, int],
    local_prop_id_to_name: Dict[int, str],
    base_vocab_size: int,
) -> None:
    """Initialize newly-added concept tokens from existing token embeddings.

    - <concept_i>: mean embedding of tokenizer(name_i) over existing vocab tokens.
    - <concept_bos>/<concept_eos>: mean embedding of anchor phrases.
    """
    if model.qwen_vlm is None:
        return
    input_emb = model.qwen_vlm.get_input_embeddings()
    output_emb = model.qwen_vlm.get_output_embeddings()
    if input_emb is None or not hasattr(input_emb, "weight"):
        return

    in_w: torch.Tensor = input_emb.weight.data
    out_w: Optional[torch.Tensor] = None
    if output_emb is not None and hasattr(output_emb, "weight"):
        out_w = output_emb.weight.data

    if base_vocab_size <= 0 or base_vocab_size > in_w.shape[0]:
        base_vocab_size = int(in_w.shape[0])

    with torch.no_grad():
        fallback = in_w[:base_vocab_size].mean(dim=0)
        inited = 0

        def _encode_existing_ids(text: str) -> List[int]:
            ids = tokenizer.encode(text, add_special_tokens=False)
            return [int(i) for i in ids if 0 <= int(i) < base_vocab_size]

        def _mean_vec_from_text(text: str) -> torch.Tensor:
            ids = _encode_existing_ids(text)
            if not ids:
                return fallback
            idx = torch.tensor(ids, dtype=torch.long, device=in_w.device)
            return in_w.index_select(0, idx).mean(dim=0)

        bos_vec = _mean_vec_from_text("start of concept sequence")
        eos_vec = _mean_vec_from_text("end of concept sequence")
        in_w[concept_bos_token_id].copy_(bos_vec)
        in_w[concept_eos_token_id].copy_(eos_vec)
        if out_w is not None:
            out_w[concept_bos_token_id].copy_(bos_vec)
            out_w[concept_eos_token_id].copy_(eos_vec)
        inited += 2

        for local_id, tok_id in concept_token_ids.items():
            name = str(local_prop_id_to_name.get(local_id, f"concept {local_id}"))
            vec = _mean_vec_from_text(name)
            in_w[int(tok_id)].copy_(vec)
            if out_w is not None:
                out_w[int(tok_id)].copy_(vec)
            inited += 1

    print(
        "[Tokenizer] concept token embeddings initialized "
        f"from existing text-token embeddings: {inited} tokens"
    )


# ════════════════════ Checkpoint restore ═════════════════════════


def load_checkpoint_state_dict(checkpoint_dir: str) -> Dict[str, torch.Tensor]:
    ckpt = Path(checkpoint_dir)
    safetensors_path = ckpt / "model.safetensors"
    if safetensors_path.exists():
        from safetensors.torch import load_file
        return load_file(str(safetensors_path), device="cpu")
    index = ckpt / "model.safetensors.index.json"
    if index.is_file():
        from safetensors.torch import load_file
        state = {}
        for shard in sorted(set(json.loads(index.read_bytes())["weight_map"].values())):
            if Path(shard).name != shard:
                raise ValueError("Expected shard filenames in checkpoint directory")
            state.update(load_file(str(ckpt / shard), device="cpu"))
        return state
    pt_path = ckpt / "pytorch_model.bin"
    if pt_path.exists():
        payload = torch.load(str(pt_path), map_location="cpu")
        if isinstance(payload, dict):
            return payload
    raise FileNotFoundError(f"No model weights found in checkpoint: {checkpoint_dir}")


def load_model_from_checkpoint(
    model: PropositionActivationModel, checkpoint_dir: str
) -> Tuple[int, int, int]:
    """Load checkpoint and guarantee lm_head consistency.

    Bug 2 fix: when ``qwen_vlm.lm_head.weight`` is missing (tied-embedding
    checkpoints), copy ``embed_tokens.weight`` into ``lm_head.weight`` and
    re-tie. Otherwise the prior text-mean concept-token init persists on the
    output side and corrupts generative concept logits.
    """
    ckpt_state = load_checkpoint_state_dict(checkpoint_dir)
    model_state = model.state_dict()
    matched: Dict[str, torch.Tensor] = {}
    shape_mismatch = 0
    for k, v in ckpt_state.items():
        if k not in model_state:
            continue
        if tuple(model_state[k].shape) != tuple(v.shape):
            shape_mismatch += 1
            continue
        matched[k] = v
    missing, unexpected = model.load_state_dict(matched, strict=False)
    missing_list = list(missing)
    if not matched or shape_mismatch or set(missing_list) - {"qwen_vlm.lm_head.weight"}:
        raise ValueError(f"Incompatible V2 checkpoint, missing={missing_list[:4]}, mismatches={shape_mismatch}")
    expected_tied_missing = ["qwen_vlm.lm_head.weight"]
    if missing_list == expected_tied_missing:
        print(
            "[CheckpointRestore] missing only tied lm_head weight; "
            "this is expected for tied-embedding checkpoints."
        )
    qwen_vlm = getattr(model, "qwen_vlm", None)
    if qwen_vlm is not None and "qwen_vlm.lm_head.weight" in missing_list:
        try:
            in_emb = qwen_vlm.get_input_embeddings()
            out_emb = qwen_vlm.get_output_embeddings()
        except Exception:
            in_emb = out_emb = None
        if (
            in_emb is not None
            and out_emb is not None
            and hasattr(in_emb, "weight")
            and hasattr(out_emb, "weight")
            and in_emb.weight.data_ptr() != out_emb.weight.data_ptr()
        ):
            with torch.no_grad():
                if tuple(out_emb.weight.shape) == tuple(in_emb.weight.shape):
                    out_emb.weight.data.copy_(in_emb.weight.data)
                    print(
                        "[CheckpointRestore] lm_head.weight was missing; "
                        "copied from embed_tokens to keep concept-token rows "
                        "aligned with trained input embeddings."
                    )
        if hasattr(qwen_vlm, "tie_weights"):
            try:
                qwen_vlm.tie_weights()
            except Exception:
                pass
    print(
        "[CheckpointRestore] "
        f"matched={len(matched)} missing={len(missing_list)} "
        f"unexpected={len(unexpected)} shape_mismatch={shape_mismatch}"
    )
    return len(matched), len(missing), len(unexpected)


# ════════════════════ Teacher-forcing metrics ═════════════════════


def decode_concept_logits_to_multihot(
    pred_token_ids: np.ndarray,
    num_props: int,
    concept_eos_token_id: int,
    token_to_local_prop_id: Dict[int, int],
    shift_labels: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Decode predicted next-token ids into concept-set multi-hot [N, P].

    When ``shift_labels`` is provided, iteration is anchored on positions
    whose *gold* label is a concept token (``concept_*``). This excludes
    reasoning, ``<concept_bos>``, ``<concept_eos>`` and padding from the
    metric — neither special token contributes to F1 even if argmax happens
    to land on one of them, and reasoning argmax cannot leak into the
    concept set. ``concept_eos_token_id`` is kept as a parameter for
    backward compatibility (used by the legacy break-on-EOS path below).
    """
    N = pred_token_ids.shape[0]
    preds = np.zeros((N, num_props), dtype=np.float32)
    if pred_token_ids.shape[1] <= 0:
        return preds

    if shift_labels is not None:
        # Strict label-anchored decoding: only positions where the gold
        # label is a concept_* token contribute.
        T = min(pred_token_ids.shape[1], shift_labels.shape[1])
        for i in range(N):
            for t in range(T):
                gold_label = int(shift_labels[i, t])
                if gold_label not in token_to_local_prop_id:
                    continue  # reasoning / BOS / EOS / pad — skip
                pred_tok = int(pred_token_ids[i, t])
                if pred_tok < 0:
                    continue
                pred_local = token_to_local_prop_id.get(pred_tok)
                if pred_local is not None and 0 <= pred_local < num_props:
                    preds[i, pred_local] = 1.0
        return preds

    # Legacy: scan-until-EOS over the prediction stream. Kept for callers
    # that don't yet pass shift_labels.
    for i in range(N):
        for t in range(pred_token_ids.shape[1]):
            tok = int(pred_token_ids[i, t])
            if tok < 0:
                continue
            if tok == concept_eos_token_id:
                break
            local_prop_id = token_to_local_prop_id.get(tok, None)
            if local_prop_id is not None and 0 <= local_prop_id < num_props:
                preds[i, local_prop_id] = 1.0
    return preds


def calc_set_metrics(
    gold_multihot: np.ndarray, pred_multihot: np.ndarray
) -> Dict[str, float]:
    """Micro + macro precision/recall/F1 from multi-hot arrays."""
    N, P = gold_multihot.shape

    tp = float(((pred_multihot == 1) & (gold_multihot == 1)).sum())
    fp = float(((pred_multihot == 1) & (gold_multihot == 0)).sum())
    fn = float(((pred_multihot == 0) & (gold_multihot == 1)).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)

    per_prop_f1: List[float] = []
    per_prop_prec: List[float] = []
    per_prop_rec: List[float] = []
    for j in range(P):
        y = gold_multihot[:, j]
        p = pred_multihot[:, j]
        if y.sum() == 0 and p.sum() == 0:
            continue
        tp_j = float(((p == 1) & (y == 1)).sum())
        fp_j = float(((p == 1) & (y == 0)).sum())
        fn_j = float(((p == 0) & (y == 1)).sum())
        prec_j = tp_j / max(tp_j + fp_j, 1)
        rec_j = tp_j / max(tp_j + fn_j, 1)
        f1_j = 2 * prec_j * rec_j / max(prec_j + rec_j, 1e-8)
        per_prop_prec.append(prec_j)
        per_prop_rec.append(rec_j)
        per_prop_f1.append(f1_j)

    macro_prec = float(np.mean(per_prop_prec)) if per_prop_prec else 0.0
    macro_rec = float(np.mean(per_prop_rec)) if per_prop_rec else 0.0
    macro_f1 = float(np.mean(per_prop_f1)) if per_prop_f1 else 0.0

    exact_match = float((pred_multihot == gold_multihot).all(axis=1).mean())

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "exact_match": exact_match,
    }


def build_compute_metrics(
    num_props: int,
    concept_eos_token_id: int,
    token_to_local_prop_id: Dict[int, int],
):
    def compute_metrics(eval_pred) -> Dict[str, float]:
        pred_token_ids = eval_pred.predictions
        if isinstance(pred_token_ids, (tuple, list)):
            pred_token_ids = pred_token_ids[0]
        label_ids = eval_pred.label_ids
        labels_seq: Optional[np.ndarray] = None
        if isinstance(label_ids, (tuple, list)):
            labels_seq = np.asarray(label_ids[0])
            gold_multihot = np.asarray(label_ids[1])
        else:
            labels_seq = np.asarray(label_ids)
            gold_multihot = np.zeros((labels_seq.shape[0], num_props), dtype=np.float32)
        # Causal LM shift: prediction at position t targets labels[t+1].
        # ``preprocess_logits_for_metrics`` already returns argmax over
        # logits[:, :-1, :], so we align it with labels[:, 1:].
        shift_labels: Optional[np.ndarray] = None
        if labels_seq is not None and labels_seq.ndim == 2 and labels_seq.shape[1] > 1:
            shift_labels = labels_seq[:, 1:]
        pred_multihot = decode_concept_logits_to_multihot(
            pred_token_ids=np.asarray(pred_token_ids),
            num_props=num_props,
            concept_eos_token_id=concept_eos_token_id,
            token_to_local_prop_id=token_to_local_prop_id,
            shift_labels=shift_labels,
        )
        return calc_set_metrics(gold_multihot, pred_multihot)

    return compute_metrics


def preprocess_logits_for_metrics(logits, labels):
    """Reduce eval-time memory by keeping only argmax tokens at supervised positions."""
    if isinstance(logits, (tuple, list)):
        logits = logits[0]
    if labels is None:
        return torch.argmax(logits, dim=-1).to(torch.int32)
    if isinstance(labels, (tuple, list)):
        labels = labels[0]
    next_token_ids = torch.argmax(logits[:, :-1, :], dim=-1).to(torch.int32)
    target_mask = labels[:, 1:] != CONCEPT_PAD_ID
    ignored = torch.full_like(next_token_ids, -1)
    return torch.where(target_mask, next_token_ids, ignored)


# ════════════════════ Eval-only Trainer ═════════════════════════════


class PropositionEvalTrainer(Trainer):
    """Lightweight Trainer used for inference only.

    - Sets ``label_names`` so HF Trainer keeps both ``labels`` and
      ``labels_multihot`` available to ``compute_metrics``.
    - Overrides ``prediction_step`` to skip the model's full-vocab CE during
      ``trainer.predict`` — labels are popped before forward, slashing eval
      memory; HF Trainer would otherwise compute CE over the entire vocab.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._label_names = ["labels", "labels_multihot"]

    def prediction_step(
        self,
        model: torch.nn.Module,
        inputs: Dict[str, Any],
        prediction_loss_only: bool,
        ignore_keys: Optional[List[str]] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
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


# ════════════════════ Generative inference ═════════════════════════


def local_ids_to_prop_names(
    local_ids: List[int], local_prop_id_to_name: Dict[int, str]
) -> List[str]:
    return [local_prop_id_to_name[lid] for lid in local_ids if lid in local_prop_id_to_name]


@torch.no_grad()
def constrained_decode_prop_sets(
    model: PropositionActivationModel,
    dataset: PropositionDataset,
    batch_size: int,
    local_prop_id_to_name: Dict[int, str],
    tokenizer: Any,
    reasoning_max_new_tokens: int,
    max_new_tokens: int,
) -> Tuple[List[str], List[List[str]]]:
    """Batched CoT + concept decoding.

    ``reasoning_max_new_tokens=0`` skips stage 1 and only runs the constrained
    concept-token decoding (closer to teacher-forcing). When > 0 the model
    first free-generates reasoning, then constrained-decodes concept tokens
    (Bug 3 fix is implemented inside ``model.generate_reasoning_and_concepts``).
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    all_reasoning_texts: List[str] = []
    all_pred_prop_names: List[List[str]] = []
    total_batches = len(loader)
    pad_token_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)
    if hasattr(tokenizer, "padding_side") and tokenizer.padding_side != "left":
        tokenizer.padding_side = "left"
    for batch_idx, batch in enumerate(
        tqdm(loader, total=total_batches, desc="[Generative] decoding", dynamic_ncols=True),
        start=1,
    ):
        inp = batch["input_ids"]
        attn = batch["attention_mask"]
        mm = batch["mm_token_type_ids"]
        pv = batch["pixel_values"]
        grid = batch["image_grid_thw"]
        prompt_length = batch.get("prompt_length")
        B = inp.shape[0]
        if prompt_length is None:
            raise KeyError("Batch missing prompt_length; dataset/collate mismatch.")
        prompt_lens = [max(1, int(x)) for x in prompt_length.tolist()]
        max_prompt = max(prompt_lens)
        prompt_ids = torch.full((B, max_prompt), fill_value=pad_token_id, dtype=inp.dtype)
        prompt_attn = torch.zeros((B, max_prompt), dtype=attn.dtype)
        prompt_mm = torch.zeros((B, max_prompt), dtype=mm.dtype)
        for i, plen in enumerate(prompt_lens):
            start = max_prompt - plen
            prompt_ids[i, start:] = inp[i, :plen]
            prompt_attn[i, start:] = attn[i, :plen]
            prompt_mm[i, start:] = mm[i, :plen]

        if int(reasoning_max_new_tokens) <= 0:
            pred_local_batch = model.generate_constrained_concepts(
                pixel_values=pv,
                image_grid_thw=grid,
                input_ids=prompt_ids,
                attention_mask=prompt_attn,
                mm_token_type_ids=prompt_mm,
                max_new_tokens=max_new_tokens,
            )
            reasoning_batch: List[List[int]] = [[] for _ in range(B)]
        else:
            prompt_starts = [max_prompt - plen for plen in prompt_lens]
            reasoning_batch, pred_local_batch = model.generate_reasoning_and_concepts(
                pixel_values=pv,
                image_grid_thw=grid,
                input_ids=prompt_ids,
                attention_mask=prompt_attn,
                mm_token_type_ids=prompt_mm,
                reasoning_max_new_tokens=reasoning_max_new_tokens,
                concept_max_new_tokens=max_new_tokens,
                prompt_lengths=prompt_lens,
                prompt_starts=prompt_starts,
            )

        for b in range(B):
            tok_ids = reasoning_batch[b] if b < len(reasoning_batch) else []
            txt = tokenizer.decode(tok_ids, skip_special_tokens=True).strip()
            all_reasoning_texts.append(txt)
            lids = pred_local_batch[b] if b < len(pred_local_batch) else []
            all_pred_prop_names.append(local_ids_to_prop_names(lids, local_prop_id_to_name))

        del batch, inp, attn, mm, pv, grid, prompt_ids, prompt_attn, prompt_mm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        if batch_idx % 20 == 0 or batch_idx == total_batches:
            print(
                "[Generative] "
                f"batch={batch_idx}/{total_batches}, batch_size={B}, "
                f"decoded_samples={len(all_pred_prop_names)}"
            )
    return all_reasoning_texts, all_pred_prop_names


# ════════════════════ Generative-side metrics ═════════════════════


def metrics_from_generated_prop_sets(
    dataset: PropositionDataset,
    pred_prop_names_per_sample: List[List[str]],
    num_props: int,
    local_prop_id_to_name: Dict[int, str],
) -> Dict[str, float]:
    """Compute set metrics from generated concept names against dataset gold."""
    name_to_local = {v: int(k) for k, v in local_prop_id_to_name.items()}
    n = min(len(dataset.samples), len(pred_prop_names_per_sample))
    gold_mh = np.zeros((n, num_props), dtype=np.float32)
    pred_mh = np.zeros((n, num_props), dtype=np.float32)
    for i in range(n):
        sample = dataset.samples[i]
        for lid in dataset.get_selected_target_prop_ids(sample):
            if 0 <= lid < num_props:
                gold_mh[i, lid] = 1.0
        for name in pred_prop_names_per_sample[i]:
            lid = name_to_local.get(name)
            if lid is not None and 0 <= lid < num_props:
                pred_mh[i, lid] = 1.0
    return calc_set_metrics(gold_mh, pred_mh)
