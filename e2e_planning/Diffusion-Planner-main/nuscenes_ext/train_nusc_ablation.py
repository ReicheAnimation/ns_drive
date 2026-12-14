"""Ablation training entrypoint.

Same schedule / DDP / EMA as v2. Adds a required --variant selecting one of
{v3, v4, v5, v6, v7, v8}. Checkpoints land in
`training_log/nusc_diffusion_planner_ablation/{variant}/kb_{kb}/<stamp>/`.

Usage::
    torchrun --nproc-per-node 8 -m nuscenes_ext.train_nusc_ablation \
        --variant v3 --kb best \
        --index_dir nuscenes_ext/index_v2 \
        --save_dir training_log/nusc_diffusion_planner_ablation
"""
import argparse
import json
import os
import time
from datetime import datetime

import torch
from timm.utils import ModelEma
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from diffusion_planner.utils import ddp
from diffusion_planner.utils.lr_schedule import CosineAnnealingWarmUpRestarts
from diffusion_planner.utils.train_utils import set_seed, save_model, resume_model

from nuscenes_ext.configs.default import NuscConfig
from nuscenes_ext.nusc_dataset_v2 import NuscDiffusionDatasetV2, collate_fn_v2
from nuscenes_ext.nusc_dit_ablation import NuscDiffusionPlannerAblation, VARIANT_SLOTS
from nuscenes_ext.train_epoch import train_one_epoch


def build_args() -> NuscConfig:
    parser = argparse.ArgumentParser()
    cfg = NuscConfig()
    cfg.index_dir = "nuscenes_ext/index_v2"
    cfg.vision_root = ""  # Keep indexed paths unless explicitly remapped.
    for k, v in cfg.to_dict().items():
        if isinstance(v, bool):
            parser.add_argument(f"--{k}", default=v, type=lambda s: s.lower() in ("1", "true", "y", "yes"))
        elif isinstance(v, tuple):
            continue
        elif v is None:
            parser.add_argument(f"--{k}", default=None)
        else:
            parser.add_argument(f"--{k}", default=v, type=type(v))
    parser.add_argument("--kb", choices=("best", "zero"), required=True)
    parser.add_argument("--variant", choices=tuple(VARIANT_SLOTS.keys()), required=True,
                        help="Which slot subset to use.")
    args = parser.parse_args()
    for k, v in vars(args).items():
        if k in ("kb", "variant"):
            continue
        setattr(cfg, k, v)
    cfg.kb = args.kb
    cfg.variant = args.variant
    return cfg


def main():
    args = build_args()
    global_rank, local_rank, world_size = ddp.ddp_setup_universal(True, args)
    set_seed(args.seed + global_rank)

    if global_rank == 0:
        print(f"------------- ablation {args.variant} (kb={args.kb}) slots={VARIANT_SLOTS[args.variant]} -------------")
        print(f"Batch size: {args.batch_size}, LR: {args.learning_rate}, epochs: {args.train_epochs}")

    if args.resume_model_path is not None:
        save_path = args.resume_model_path
    else:
        stamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        save_path = os.path.join(args.save_dir, args.variant, f"kb_{args.kb}", stamp)
        if global_rank == 0:
            os.makedirs(save_path, exist_ok=True)
    if global_rank == 0:
        with open(os.path.join(save_path, "args.json"), "w") as f:
            json.dump({k: v for k, v in vars(args).items() if not callable(v)},
                      f, indent=2, default=str)

    train_ds = NuscDiffusionDatasetV2(
        os.path.join(args.index_dir, "train.pkl"),
        os.path.join(args.index_dir, "normalization.json"),
        kb=args.kb,
        split="train",
        vision_root=args.vision_root or None,
    )
    if args.limit_train is not None:
        train_ds.records = train_ds.records[: int(args.limit_train)]
    if global_rank == 0:
        print(f"Train samples: {len(train_ds)}")

    if args.ddp:
        sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=global_rank, shuffle=True)
    else:
        sampler = None
    if args.batch_size < world_size or args.batch_size % world_size:
        raise ValueError("Global batch_size must be a positive multiple of world_size")
    per_gpu_bs = args.batch_size // world_size
    loader = DataLoader(train_ds, sampler=sampler, batch_size=per_gpu_bs,
                        shuffle=(sampler is None), num_workers=args.num_workers,
                        pin_memory=True, drop_last=True, collate_fn=collate_fn_v2)

    if args.ddp:
        torch.distributed.barrier()

    model = NuscDiffusionPlannerAblation(args, variant=args.variant).to(
        local_rank if args.device == "cuda" else args.device
    )
    if args.ddp:
        model = DDP(model, device_ids=[local_rank])

    ema = ModelEma(model, decay=0.999, device=args.device) if args.use_ema else None
    if global_rank == 0:
        n = sum(p.numel() for p in ddp.get_model(model, args.ddp).parameters())
        print(f"Model params: {n:,}")

    optimizer = torch.optim.AdamW(ddp.get_model(model, args.ddp).parameters(), lr=args.learning_rate)
    scheduler = CosineAnnealingWarmUpRestarts(optimizer, args.train_epochs, args.warm_up_epoch)

    init_epoch = 0
    if args.resume_model_path is not None:
        model, optimizer, scheduler, init_epoch, _, ema = resume_model(
            args.resume_model_path, model, optimizer, scheduler, ema, args.device,
        )

    if args.ddp:
        torch.distributed.barrier()

    for epoch in range(init_epoch, args.train_epochs):
        t0 = time.time()
        if global_rank == 0:
            print(f"Epoch {epoch + 1}/{args.train_epochs}")
        mean_loss = train_one_epoch(loader, model, optimizer, args, ema)
        scheduler.step()
        if args.ddp and sampler is not None:
            sampler.set_epoch(epoch + 1)
        if global_rank == 0:
            dt = time.time() - t0
            lr = optimizer.param_groups[0]["lr"]
            print(f"[epoch {epoch + 1}] loss={mean_loss:.4f} lr={lr:.2e} time={dt:.1f}s")
            if (epoch + 1) % args.save_utd == 0:
                save_model(model, optimizer, scheduler, save_path, epoch, mean_loss,
                           None, ema.ema if ema is not None else None)
                print(f"saved: {save_path}")


if __name__ == "__main__":
    main()
