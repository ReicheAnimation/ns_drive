"""One-epoch training loop."""
from typing import Optional

import torch
from torch import nn
from tqdm import tqdm

from diffusion_planner.utils import ddp
from nuscenes_ext.loss import diffusion_loss


def train_one_epoch(loader, model, optimizer, args, ema=None):
    if len(loader) == 0:
        raise ValueError("Empty planner loader; check batch_size, drop_last and limit_train")
    losses = []
    model.train()

    if args.ddp:
        torch.cuda.synchronize()

    with tqdm(loader, desc="train", unit="it", disable=(ddp.get_rank() != 0)) as bar:
        for batch in bar:
            for k, v in batch.items():
                if torch.is_tensor(v):
                    batch[k] = v.to(args.device, non_blocking=True)

            optimizer.zero_grad()
            pred_dict = model(batch)
            loss = diffusion_loss(pred_dict, args.diffusion_model_type, batch["fut_mask"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)

            if args.ddp:
                torch.cuda.synchronize()

            losses.append(loss.item())
            bar.set_postfix(loss=f"{loss.item():.4f}")

    mean = sum(losses) / max(1, len(losses))
    if args.ddp:
        t = torch.tensor([mean], device=args.device)
        torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.AVG)
        mean = t.item()
    if ddp.get_rank() == 0:
        print(f"epoch mean loss: {mean:.4f}")
    return mean
