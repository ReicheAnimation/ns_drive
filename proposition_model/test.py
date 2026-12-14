#!/usr/bin/env python3
"""Standalone test script for the proposition activation model.

Decoupled from ``train.py``: imports only ``dataset``, ``model``, and the
shared ``eval_utils`` helpers. Supports both teacher-forcing and free
generative evaluation in a single CLI.

Examples
--------

Teacher-forcing on test split, drivelmm-mixed (recommended for the released
checkpoints which were trained with DriveLMM mix):

    python proposition_model/test.py \
        --checkpoint proposition_model/checkpoints_run/checkpoint-50079 \
        --output-dir proposition_model/eval_run \
        --split test --top-k-per-template 64 \
        --per-view-width 384 --per-view-height 216 \
        --mode teacher_forcing

Generative (CoT + concept) decoding:

    python proposition_model/test.py \
        --checkpoint proposition_model/checkpoints_run/checkpoint-50079 \
        --output-dir proposition_model/eval_gen \
        --split test --top-k-per-template 64 \
        --per-view-width 384 --per-view-height 216 \
        --mode generative \
        --reasoning-max-new-tokens 512 \
        --concept-max-new-tokens 32 \
        --sample-outputs-count 20

Run both:

    python proposition_model/test.py ... --mode both
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import TrainingArguments

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from proposition_model.dataset import collate_fn
# Match train.py: the trained checkpoints expect the V2 stitched panorama +
# ego-speed prompt format, so eval must use the same dataset class.
from proposition_model.dataset_v2 import PropositionDatasetV2 as PropositionDataset
from proposition_model.eval_utils import (
    EvalDataArguments,
    PropositionEvalTrainer,
    build_compute_metrics,
    build_mixed_train_records,
    constrained_decode_prop_sets,
    get_processor,
    init_concept_token_embeddings_from_text,
    load_model_from_checkpoint,
    load_train_samples,
    metrics_from_generated_prop_sets,
    preprocess_logits_for_metrics,
    resolve_split_paths,
    select_topk_props_by_template,
)
from proposition_model.model import (
    PropositionActivationConfig,
    PropositionActivationModel,
)


DEFAULT_QWEN = str(PROJECT_ROOT / "checkpoints" / "qwen_checkpoint" / "2b")
DEFAULT_IMAGE_ROOT = "/path/to/nuscenes"


# ════════════════════ CLI ════════════════════════════════════════════


@dataclass
class TestArgs:
    checkpoint: str
    output_dir: str
    mode: str = "teacher_forcing"  # teacher_forcing | generative | both
    split: str = "test"
    test_data: str = ""
    val_data: str = ""
    train_data: str = "proposition_model/train_data.json"
    prop_vocab: str = "proposition_model/prop_vocab.json"
    image_root: str = DEFAULT_IMAGE_ROOT
    qwen_model: str = DEFAULT_QWEN
    top_k_per_template: int = 7
    per_view_width: int = 640
    per_view_height: int = 360
    per_device_eval_batch_size: int = 4
    prompt_concept_examples_k: int = 64
    reasoning_max_new_tokens: int = 192
    concept_max_new_tokens: int = 32
    metrics_output: str = ""
    sample_outputs_output: str = ""
    sample_outputs_count: int = 20
    split_output_dir: str = "proposition_model/splits"
    split_ratio: str = "7:1:2"
    split_seed: int = 42
    mix_with_drivelmm: bool = True
    drivelmm_train_data: str = "drivelmmo1/DriveLMMo1_TRAIN.json"


def _parse_args() -> TestArgs:
    parser = argparse.ArgumentParser(
        description="Standalone proposition-model test runner (teacher-forcing + generative)."
    )
    parser.add_argument("--checkpoint", required=True, help="HF checkpoint directory")
    parser.add_argument("--output-dir", required=True, help="Directory for metrics / sample outputs")
    parser.add_argument(
        "--mode",
        choices=("teacher_forcing", "generative", "both"),
        default="teacher_forcing",
        help="Which evaluation path to run.",
    )
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--test-data", default="", help="Optional explicit test split JSON")
    parser.add_argument("--val-data", default="", help="Optional explicit val split JSON")
    parser.add_argument("--train-data", default="proposition_model/train_data.json")
    parser.add_argument("--prop-vocab", default="proposition_model/prop_vocab.json")
    parser.add_argument("--image-root", default=DEFAULT_IMAGE_ROOT)
    parser.add_argument("--qwen-model", default=DEFAULT_QWEN)
    parser.add_argument("--top-k-per-template", type=int, default=64)
    parser.add_argument("--per-view-width", type=int, default=384)
    parser.add_argument("--per-view-height", type=int, default=216)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=4)
    parser.add_argument("--prompt-concept-examples-k", type=int, default=64)
    parser.add_argument(
        "--reasoning-max-new-tokens",
        type=int,
        default=192,
        help="Free CoT generation length (generative mode only). Set 0 to skip CoT.",
    )
    parser.add_argument(
        "--concept-max-new-tokens",
        type=int,
        default=32,
        help="Constrained concept-token generation length (generative mode only).",
    )
    parser.add_argument("--metrics-output", default="", help="Defaults under <output-dir>")
    parser.add_argument("--sample-outputs-output", default="", help="Defaults under <output-dir>")
    parser.add_argument("--sample-outputs-count", type=int, default=20)
    parser.add_argument("--split-output-dir", default="proposition_model/splits")
    parser.add_argument("--split-ratio", default="7:1:2")
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--mix-with-drivelmm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use DriveLMM-mixed records (action-only, with reasoning) for eval.",
    )
    parser.add_argument(
        "--drivelmm-train-data",
        default="drivelmmo1/DriveLMMo1_TRAIN.json",
    )
    ns = parser.parse_args()
    return TestArgs(
        checkpoint=ns.checkpoint,
        output_dir=ns.output_dir,
        mode=ns.mode,
        split=ns.split,
        test_data=ns.test_data,
        val_data=ns.val_data,
        train_data=ns.train_data,
        prop_vocab=ns.prop_vocab,
        image_root=ns.image_root,
        qwen_model=ns.qwen_model,
        top_k_per_template=ns.top_k_per_template,
        per_view_width=ns.per_view_width,
        per_view_height=ns.per_view_height,
        per_device_eval_batch_size=ns.per_device_eval_batch_size,
        prompt_concept_examples_k=ns.prompt_concept_examples_k,
        reasoning_max_new_tokens=ns.reasoning_max_new_tokens,
        concept_max_new_tokens=ns.concept_max_new_tokens,
        metrics_output=ns.metrics_output,
        sample_outputs_output=ns.sample_outputs_output,
        sample_outputs_count=ns.sample_outputs_count,
        split_output_dir=ns.split_output_dir,
        split_ratio=ns.split_ratio,
        split_seed=ns.split_seed,
        mix_with_drivelmm=bool(ns.mix_with_drivelmm),
        drivelmm_train_data=ns.drivelmm_train_data,
    )


# ════════════════════ Setup helpers ══════════════════════════════════


def _resolve_eval_split_path(args: TestArgs, data_args: EvalDataArguments) -> Tuple[str, str]:
    """Return (train_data_path, eval_split_path) for the requested split."""
    train_data_path, val_data_path, test_data_path = resolve_split_paths(data_args)
    if args.split == "val":
        return train_data_path, args.val_data or val_data_path
    return train_data_path, args.test_data or test_data_path


def _build_label_space(
    args: TestArgs, train_data_path: str
) -> Tuple[List[int], Dict[str, List[int]], Dict[int, str], int]:
    selected_global_prop_ids, template_selected_global_prop_ids = select_topk_props_by_template(
        train_data_path=train_data_path,
        top_k_per_template=args.top_k_per_template,
    )
    n_props = len(selected_global_prop_ids)
    with open(args.prop_vocab, "r", encoding="utf-8") as f:
        vocab_data = json.load(f)
    global_prop_id_to_name = {
        int(p.get("id", idx)): str(p.get("name", f"prop_{idx}"))
        for idx, p in enumerate(vocab_data.get("propositions", []))
        if isinstance(p, dict)
    }
    local_prop_id_to_name = {
        local_id: global_prop_id_to_name.get(global_id, f"prop_{global_id}")
        for local_id, global_id in enumerate(selected_global_prop_ids)
    }
    return (
        selected_global_prop_ids,
        template_selected_global_prop_ids,
        local_prop_id_to_name,
        n_props,
    )


def _setup_model_and_tokenizer(
    args: TestArgs,
    n_props: int,
    local_prop_id_to_name: Dict[int, str],
) -> Tuple[PropositionActivationModel, Any, int, int, Dict[int, int], Dict[int, int]]:
    print(f"[Test] loading checkpoint config from {args.checkpoint}")
    config = PropositionActivationConfig.from_pretrained(args.checkpoint)
    model = PropositionActivationModel(config)
    model.init_vision_tower(
        device=getattr(args, "device", None) or ("cuda:0" if torch.cuda.is_available() else "cpu"),
        freeze=True,
        freeze_lm=False,
    )

    processor = get_processor(config.qwen_model_name)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise RuntimeError("Processor has no tokenizer.")
    if hasattr(tokenizer, "padding_side"):
        tokenizer.padding_side = "left"
        print(f"[Tokenizer] padding_side={tokenizer.padding_side}")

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
    token_to_local_prop_id = {tid: lid for lid, tid in concept_token_ids.items()}

    model.resize_concept_token_embeddings(len(tokenizer))
    init_concept_token_embeddings_from_text(
        model=model,
        tokenizer=tokenizer,
        concept_bos_token_id=concept_bos_token_id,
        concept_eos_token_id=concept_eos_token_id,
        concept_token_ids=concept_token_ids,
        local_prop_id_to_name=local_prop_id_to_name,
        base_vocab_size=base_vocab_size,
    )
    load_model_from_checkpoint(model, args.checkpoint)
    pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    model.set_concept_decoding_config(
        concept_bos_token_id=concept_bos_token_id,
        concept_eos_token_id=concept_eos_token_id,
        concept_pad_token_id=pad_token_id,
        concept_token_ids=concept_token_ids,
    )
    model.eval()
    return model, processor, concept_bos_token_id, concept_eos_token_id, concept_token_ids, token_to_local_prop_id


def _build_eval_dataset(
    args: TestArgs,
    eval_split_path: str,
    selected_global_prop_ids: List[int],
    template_selected_global_prop_ids: Dict[str, List[int]],
    local_prop_id_to_name: Dict[int, str],
    processor: Any,
    n_props: int,
    concept_bos_token_id: int,
    concept_eos_token_id: int,
    concept_token_ids: Dict[int, int],
    pad_token_id: int,
) -> PropositionDataset:
    records_override = None
    if args.mix_with_drivelmm:
        drivelmm_path = Path(args.drivelmm_train_data)
        if not drivelmm_path.is_absolute():
            drivelmm_path = PROJECT_ROOT / drivelmm_path
        if not drivelmm_path.exists():
            raise FileNotFoundError(f"DriveLMM train data not found: {drivelmm_path}")
        kb_samples = load_train_samples(eval_split_path)
        # Action-only records ensure every eval sample carries
        # `target_reasoning_text`. Without this the test split JSON has no
        # reasoning field and teacher-forcing input distribution diverges
        # from training (Bug 1).
        records_override = build_mixed_train_records(
            drivelmm_train_data=str(drivelmm_path),
            kb_train_samples=kb_samples,
            include_non_action=False,
        )

    eval_ds = PropositionDataset(
        data_file=eval_split_path,
        data_records=records_override,
        image_root=args.image_root,
        processor=processor,
        num_props=n_props,
        selected_global_prop_ids=selected_global_prop_ids,
        template_selected_global_prop_ids=template_selected_global_prop_ids,
        local_prop_id_to_name=local_prop_id_to_name,
        composite_view_width=args.per_view_width,
        composite_view_height=args.per_view_height,
        per_view_width=args.per_view_width,
        per_view_height=args.per_view_height,
        prompt_concept_examples_k=args.prompt_concept_examples_k,
        concept_token_ids=concept_token_ids,
        concept_bos_token_id=concept_bos_token_id,
        concept_eos_token_id=concept_eos_token_id,
        text_pad_token_id=pad_token_id,
    )
    print(f"[Test] {args.split} samples={len(eval_ds)}")
    return eval_ds


# ════════════════════ Eval modes ═════════════════════════════════════


def _run_teacher_forcing(
    args: TestArgs,
    model: PropositionActivationModel,
    eval_ds: PropositionDataset,
    n_props: int,
    concept_eos_token_id: int,
    token_to_local_prop_id: Dict[int, int],
    output_dir: Path,
) -> Dict[str, float]:
    metric_prefix = "eval" if args.split == "val" else "test"
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        remove_unused_columns=False,
        report_to="none",
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        fp16=False,
        dataloader_pin_memory=False,
    )
    trainer = PropositionEvalTrainer(
        model=model,
        args=training_args,
        data_collator=collate_fn,
        preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        compute_metrics=build_compute_metrics(
            num_props=n_props,
            concept_eos_token_id=concept_eos_token_id,
            token_to_local_prop_id=token_to_local_prop_id,
        ),
    )
    print(f"[TeacherForcing] running predict on {args.split} split …")
    eval_results = trainer.predict(eval_ds, metric_key_prefix=metric_prefix)
    eval_metrics = eval_results.metrics
    summary = {
        k: float(v)
        for k, v in eval_metrics.items()
        if k.startswith(metric_prefix + "_") and isinstance(v, (int, float))
    }
    return summary


def _run_generative(
    args: TestArgs,
    model: PropositionActivationModel,
    eval_ds: PropositionDataset,
    tokenizer: Any,
    local_prop_id_to_name: Dict[int, str],
    n_props: int,
    output_dir: Path,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    print(
        "[Generative] reasoning_max_new_tokens="
        f"{args.reasoning_max_new_tokens}, "
        f"concept_max_new_tokens={args.concept_max_new_tokens}, "
        f"batch_size={args.per_device_eval_batch_size}"
    )
    reasoning_texts, pred_prop_names = constrained_decode_prop_sets(
        model=model,
        dataset=eval_ds,
        batch_size=args.per_device_eval_batch_size,
        local_prop_id_to_name=local_prop_id_to_name,
        tokenizer=tokenizer,
        reasoning_max_new_tokens=args.reasoning_max_new_tokens,
        max_new_tokens=args.concept_max_new_tokens,
    )
    metrics = metrics_from_generated_prop_sets(
        dataset=eval_ds,
        pred_prop_names_per_sample=pred_prop_names,
        num_props=n_props,
        local_prop_id_to_name=local_prop_id_to_name,
    )

    sample_rows: List[Dict[str, Any]] = []
    if args.sample_outputs_count > 0:
        n = min(
            args.sample_outputs_count,
            len(eval_ds.samples),
            len(reasoning_texts),
            len(pred_prop_names),
        )
        for i in range(n):
            sample = eval_ds.samples[i]
            gt_local = sorted(eval_ds.get_selected_target_prop_ids(sample))
            sample_rows.append(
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
    return metrics, sample_rows


# ════════════════════ Main ═══════════════════════════════════════════


def main() -> None:
    args = _parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if not Path(args.image_root).exists():
        raise FileNotFoundError(f"image_root not found: {args.image_root}")
    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")

    data_args = EvalDataArguments(
        train_data=args.train_data,
        val_data=args.val_data,
        test_data=args.test_data,
        prop_vocab=args.prop_vocab,
        image_root=args.image_root,
        split_output_dir=args.split_output_dir,
        split_ratio=args.split_ratio,
        split_seed=args.split_seed,
        per_view_width=args.per_view_width,
        per_view_height=args.per_view_height,
        prompt_concept_examples_k=args.prompt_concept_examples_k,
        mix_with_drivelmm=args.mix_with_drivelmm,
        drivelmm_train_data=args.drivelmm_train_data,
    )
    train_data_path, eval_split_path = _resolve_eval_split_path(args, data_args)

    (
        selected_global_prop_ids,
        template_selected_global_prop_ids,
        local_prop_id_to_name,
        n_props,
    ) = _build_label_space(args, train_data_path)

    print(
        f"[TestConfig] mode={args.mode}, split={args.split}, "
        f"image_resize={args.per_view_width}x{args.per_view_height}, "
        f"top_k_per_template={args.top_k_per_template} (n_props={n_props}), "
        f"batch_size={args.per_device_eval_batch_size}, "
        f"mix_with_drivelmm={args.mix_with_drivelmm}"
    )
    print(f"[TestConfig] split_data={eval_split_path}")

    (
        model,
        processor,
        concept_bos_token_id,
        concept_eos_token_id,
        concept_token_ids,
        token_to_local_prop_id,
    ) = _setup_model_and_tokenizer(args, n_props, local_prop_id_to_name)

    pad_token_id = int(getattr(processor.tokenizer, "pad_token_id", 0) or 0)
    eval_ds = _build_eval_dataset(
        args=args,
        eval_split_path=eval_split_path,
        selected_global_prop_ids=selected_global_prop_ids,
        template_selected_global_prop_ids=template_selected_global_prop_ids,
        local_prop_id_to_name=local_prop_id_to_name,
        processor=processor,
        n_props=n_props,
        concept_bos_token_id=concept_bos_token_id,
        concept_eos_token_id=concept_eos_token_id,
        concept_token_ids=concept_token_ids,
        pad_token_id=pad_token_id,
    )

    payload: Dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "split": args.split,
        "image_resize": f"{args.per_view_width}x{args.per_view_height}",
        "mix_with_drivelmm": args.mix_with_drivelmm,
        "split_data": eval_split_path,
        "num_eval_samples": len(eval_ds),
        "top_k_per_template": args.top_k_per_template,
        "n_props": n_props,
        "mode": args.mode,
    }

    if args.mode in ("teacher_forcing", "both"):
        tf_summary = _run_teacher_forcing(
            args=args,
            model=model,
            eval_ds=eval_ds,
            n_props=n_props,
            concept_eos_token_id=concept_eos_token_id,
            token_to_local_prop_id=token_to_local_prop_id,
            output_dir=output_dir,
        )
        payload["teacher_forcing"] = tf_summary
        print("[TeacherForcing] " + json.dumps(tf_summary, ensure_ascii=False))

    if args.mode in ("generative", "both"):
        gen_metrics, sample_rows = _run_generative(
            args=args,
            model=model,
            eval_ds=eval_ds,
            tokenizer=processor.tokenizer,
            local_prop_id_to_name=local_prop_id_to_name,
            n_props=n_props,
            output_dir=output_dir,
        )
        payload["generative"] = {
            "metrics": gen_metrics,
            "reasoning_max_new_tokens": args.reasoning_max_new_tokens,
            "concept_max_new_tokens": args.concept_max_new_tokens,
        }
        print("[Generative] " + json.dumps(gen_metrics, ensure_ascii=False))
        if sample_rows:
            sample_path = (
                args.sample_outputs_output
                or str(output_dir / f"{args.split}_sample_outputs.json")
            )
            with open(sample_path, "w", encoding="utf-8") as f:
                json.dump(sample_rows, f, ensure_ascii=False, indent=2)
            print(f"[Generative] sample outputs saved to {sample_path}")

    metrics_path = (
        args.metrics_output
        or str(output_dir / f"{args.split}_metrics_{args.mode}.json")
    )
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[Test] metrics saved to {metrics_path}")


if __name__ == "__main__":
    main()
