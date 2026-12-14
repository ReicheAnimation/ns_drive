"""Single-GPU v3/kb_best training for an 8 GB Windows GPU.

The reference run used a global batch of 2048 on eight GPUs. This entrypoint
keeps that optimizer batch by accumulating ``2048 / micro_batch_size`` micro
batches. Incomplete accumulation windows are intentionally skipped, matching
the reference DDP run's ``drop_last=True`` behavior.
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

import torch
from timm.utils import ModelEma
from torch import nn
from torch.utils.data import DataLoader

from diffusion_planner.utils.lr_schedule import CosineAnnealingWarmUpRestarts
from diffusion_planner.utils.train_utils import resume_model, save_model, set_seed
from nuscenes_ext.configs.default import NuscConfig
from nuscenes_ext.loss import diffusion_loss
from nuscenes_ext.nusc_dataset_v2 import NuscDiffusionDatasetV2, collate_fn_v2
from nuscenes_ext.nusc_dit_ablation import NuscDiffusionPlannerAblation


def _bool(value):
    if isinstance(value, bool):
        return value
    return value.lower() in ("1", "true", "yes", "y", "on")


def build_args():
    here = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(here)
    workspace_root = os.path.abspath(os.path.join(project_root, "..", ".."))

    parser = argparse.ArgumentParser(
        description="Train nuScenes Diffusion Planner v3/kb_best on one GPU"
    )
    parser.add_argument(
        "--vision_root",
        default=None,
        help="Feature output directory or its features/ child.",
    )
    parser.add_argument("--index_dir", default=os.path.join(here, "index_v2"))
    parser.add_argument(
        "--save_dir",
        default=os.path.join(project_root, "training_log", "nusc_diffusion_planner_ablation_single_gpu"),
    )
    parser.add_argument("--train_epochs", type=int, default=100)
    parser.add_argument("--effective_batch_size", type=int, default=2048)
    parser.add_argument(
        "--micro_batch_size",
        type=int,
        default=128,
        help="Measured at about 2.94 GiB peak on this RTX 4070; lower if needed.",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=0,
        help="0 computes effective_batch_size / micro_batch_size automatically.",
    )
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--prefetch_factor", type=int, default=1)
    parser.add_argument("--persistent_workers", type=_bool, default=True)
    parser.add_argument("--pin_memory", type=_bool, default=True)
    parser.add_argument("--amp", type=_bool, default=True)
    parser.add_argument(
        "--amp_dtype",
        choices=("bfloat16", "float16"),
        default="bfloat16",
        help="bfloat16 is the stable default on RTX 4070 and needs no loss scaling.",
    )
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--warm_up_epoch", type=int, default=5)
    parser.add_argument("--save_utd", type=int, default=5)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--resume_model_path", default=None)
    parser.add_argument("--limit_train", type=int, default=None)
    parser.add_argument(
        "--log_file",
        default=None,
        help="Optional UTF-8 line-buffered copy of stdout/stderr for background monitoring.",
    )
    args = parser.parse_args()

    if args.micro_batch_size < 1 or args.effective_batch_size < 1:
        parser.error("batch sizes must be positive")
    if args.gradient_accumulation_steps == 0:
        if args.effective_batch_size % args.micro_batch_size != 0:
            parser.error("effective_batch_size must be divisible by micro_batch_size")
        args.gradient_accumulation_steps = args.effective_batch_size // args.micro_batch_size
    actual = args.micro_batch_size * args.gradient_accumulation_steps
    if actual != args.effective_batch_size:
        parser.error(
            "micro_batch_size * gradient_accumulation_steps must equal effective_batch_size "
            f"({args.micro_batch_size} * {args.gradient_accumulation_steps} != {args.effective_batch_size})"
        )
    if args.num_workers == 0:
        args.persistent_workers = False
    return args


class _Tee:
    """Write process output both to the original stream and to a monitor log."""
    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, text):
        self.stream.write(text)
        self.log_file.write(text)

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return self.stream.isatty()


def train_one_epoch(loader, model, optimizer, scaler, args, ema):
    model.train()
    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad(set_to_none=True)
    accum = args.gradient_accumulation_steps
    usable_micro_batches = (len(loader) // accum) * accum
    if usable_micro_batches == 0:
        raise RuntimeError(
            f"Not enough data for one effective batch: loader={len(loader)}, accumulation={accum}"
        )

    running_loss = 0.0
    update_loss = 0.0
    optimizer_updates = 0
    for micro_step, batch in enumerate(loader, start=1):
        if micro_step > usable_micro_batches:
            break
        for key, value in batch.items():
            if torch.is_tensor(value):
                batch[key] = value.to("cuda", non_blocking=True)

        amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
        with torch.amp.autocast("cuda", enabled=args.amp, dtype=amp_dtype):
            pred_dict = model.forward_train(batch)
            raw_loss = diffusion_loss(pred_dict, model.dit.model_type, batch["fut_mask"])
            scaled_loss = raw_loss / accum
        scaler.scale(scaled_loss).backward()
        value = raw_loss.detach().item()
        running_loss += value
        update_loss += value

        if micro_step % accum == 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            ema.update(model)
            optimizer_updates += 1
            print(
                f"  update {optimizer_updates}/{usable_micro_batches // accum} "
                f"loss={update_loss / accum:.4f}",
                flush=True,
            )
            update_loss = 0.0

    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    return running_loss / usable_micro_batches, optimizer_updates, peak_gib


def main():
    args = build_args()
    if args.log_file:
        log_path = os.path.abspath(args.log_file)
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        monitor_log = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = _Tee(sys.stdout, monitor_log)
        sys.stderr = _Tee(sys.stderr, monitor_log)
        print(f"[monitor] logging to {log_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; current PyTorch cannot see a CUDA GPU")
    set_seed(args.seed)
    torch.cuda.set_device(0)

    cfg = NuscConfig()
    cfg.device = "cuda"
    cfg.ddp = False
    cfg.train_epochs = args.train_epochs
    cfg.learning_rate = args.learning_rate
    cfg.warm_up_epoch = args.warm_up_epoch
    cfg.save_utd = args.save_utd
    cfg.resume_model_path = args.resume_model_path
    cfg.index_dir = args.index_dir
    cfg.vision_root = args.vision_root
    cfg.save_dir = args.save_dir
    cfg.kb = "best"
    cfg.variant = "v3"
    cfg.micro_batch_size = args.micro_batch_size
    cfg.gradient_accumulation_steps = args.gradient_accumulation_steps
    cfg.effective_batch_size = args.effective_batch_size
    cfg.amp = args.amp
    cfg.amp_dtype = args.amp_dtype
    cfg.num_workers = args.num_workers

    print("------------- v3 / kb_best / single GPU -------------")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"micro batch={args.micro_batch_size}, accumulation={args.gradient_accumulation_steps}, "
        f"effective batch={args.effective_batch_size}, AMP={args.amp} ({args.amp_dtype})"
    )
    print(f"workers={args.num_workers}, epochs={args.train_epochs}")

    if args.resume_model_path:
        save_path = os.path.abspath(args.resume_model_path)
    else:
        stamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        save_path = os.path.join(args.save_dir, "v3", "kb_best", stamp)
        os.makedirs(save_path, exist_ok=True)

    with open(os.path.join(save_path, "args.json"), "w", encoding="utf-8") as file:
        json.dump(vars(cfg), file, indent=2, default=str)

    dataset = NuscDiffusionDatasetV2(
        os.path.join(args.index_dir, "train.pkl"),
        os.path.join(args.index_dir, "normalization.json"),
        kb="best",
        split="train",
        vision_root=args.vision_root,
    )
    if args.limit_train is not None:
        dataset.records = dataset.records[: args.limit_train]

    loader_kwargs = dict(
        dataset=dataset,
        batch_size=args.micro_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        drop_last=True,
        collate_fn=collate_fn_v2,
        persistent_workers=args.persistent_workers,
    )
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(**loader_kwargs)

    model = NuscDiffusionPlannerAblation(cfg, variant="v3").cuda()
    ema = ModelEma(model, decay=0.999, device="cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = CosineAnnealingWarmUpRestarts(
        optimizer, args.train_epochs, args.warm_up_epoch
    )
    # BF16 has FP32-like exponent range and does not need dynamic loss scaling.
    use_scaler = args.amp and args.amp_dtype == "float16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    init_epoch = 0
    if args.resume_model_path:
        model, optimizer, scheduler, init_epoch, _, ema = resume_model(
            args.resume_model_path, model, optimizer, scheduler, ema, "cuda"
        )

    params = sum(parameter.numel() for parameter in model.parameters())
    print(f"samples={len(dataset)}, model params={params:,}, output={save_path}")
    print(
        f"optimizer updates/epoch={len(loader) // args.gradient_accumulation_steps}; "
        "an incomplete final accumulation window is dropped"
    )

    for epoch in range(init_epoch, args.train_epochs):
        started = time.time()
        print(f"Epoch {epoch + 1}/{args.train_epochs}")
        mean_loss, updates, peak_gib = train_one_epoch(
            loader, model, optimizer, scaler, args, ema
        )
        scheduler.step()
        elapsed = time.time() - started
        print(
            f"[epoch {epoch + 1}] loss={mean_loss:.4f} updates={updates} "
            f"lr={optimizer.param_groups[0]['lr']:.2e} peak_vram={peak_gib:.2f}GiB "
            f"time={elapsed:.1f}s"
        )
        if (epoch + 1) % args.save_utd == 0:
            save_model(
                model, optimizer, scheduler, save_path, epoch, mean_loss,
                None, ema.ema,
            )
            print(f"saved: {save_path}")


if __name__ == "__main__":
    main()
