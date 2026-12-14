"""v2 eval entrypoint — reads --kb from args.json (or CLI override)."""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from nuscenes_ext.configs.default import NuscConfig
from nuscenes_ext.metric_utils import build_seg_from_meta, make_planning_metric, report_two_conventions
from nuscenes_ext.nusc_dataset_v2 import NuscDiffusionDatasetV2, collate_fn_v2
from nuscenes_ext.nusc_dit_v2 import NuscDiffusionPlannerV2


def load_ckpt(model: torch.nn.Module, ckpt_path: str, use_ema: bool = True) -> None:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if use_ema and "ema_state_dict" in state and state["ema_state_dict"] is not None:
        sd = state["ema_state_dict"]
    else:
        sd = state.get("model", state)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[load_ckpt] missing={len(missing)} unexpected={len(unexpected)}")
        if missing:
            print("  first missing:", missing[:5])
        if unexpected:
            print("  first unexpected:", unexpected[:5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--args_json", default=None)
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--index_dir", default="nuscenes_ext/index_v2")
    parser.add_argument("--kb", choices=("best", "zero"), default=None,
                        help="Override the KB stored in args.json. Normally leave unset.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--use_ema", type=lambda s: s.lower() in ("1", "true", "y", "yes"), default=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dump_json", default=None)
    args = parser.parse_args()

    args_json = args.args_json or os.path.join(os.path.dirname(args.ckpt), "args.json")
    if os.path.isfile(args_json):
        with open(args_json) as f:
            saved = json.load(f)
    else:
        saved = {}
    cfg = NuscConfig()
    for k, v in saved.items():
        if hasattr(cfg, k):
            try:
                setattr(cfg, k, type(getattr(cfg, k))(v) if not isinstance(v, (list, tuple)) else v)
            except Exception:
                setattr(cfg, k, v)
    cfg.device = args.device
    kb = args.kb or saved.get("kb")
    if kb is None:
        raise RuntimeError("--kb missing from args.json AND CLI; cannot determine which KB to load.")
    print(f"[eval-v2] kb={kb} split={args.split}")

    ds = NuscDiffusionDatasetV2(
        os.path.join(args.index_dir, f"{args.split}.pkl"),
        os.path.join(args.index_dir, "normalization.json"),
        kb=kb,
        split=args.split,
    )
    if args.limit is not None:
        ds.records = ds.records[: int(args.limit)]
    print(f"[eval-v2] samples={len(ds)}")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_fn_v2, pin_memory=True)

    model = NuscDiffusionPlannerV2(cfg).to(cfg.device)
    load_ckpt(model, args.ckpt, use_ema=args.use_ema)
    model.eval()

    fut_mean = ds.fut_mean.to(cfg.device)
    fut_std = ds.fut_std.to(cfg.device)

    metric = make_planning_metric(n_future=cfg.fut_ts).to(cfg.device)
    have_seg = args.split == "val"

    for batch in tqdm(loader, desc=f"eval-v2 {kb}/{args.split}"):
        for k in ("vision", "ego_hist", "ego_lcf", "cmd", "decisions",
                  "fut_abs_norm", "fut_abs", "fut_mask"):
            batch[k] = batch[k].to(cfg.device, non_blocking=True)

        pred_norm = model.sample(batch)
        pred_abs = pred_norm * fut_std + fut_mean
        gt_abs = batch["fut_abs"]

        B, T, _ = pred_abs.shape
        zeros = torch.zeros(B, T, 1, device=pred_abs.device)
        pred3 = torch.cat([pred_abs, zeros], dim=-1)
        gt3 = torch.cat([gt_abs, zeros], dim=-1)
        gt_mask_2 = batch["fut_mask"].unsqueeze(-1).expand(-1, -1, 2)

        if have_seg:
            seg_batch = []
            for local_idx, rec_idx in enumerate(batch["record_index"]):
                seg = build_seg_from_meta(ds.records[rec_idx]["seg_meta"])
                seg_batch.append(seg)
            seg = torch.stack(seg_batch, dim=0).to(cfg.device)
            metric.update(pred3.clone(), gt3.clone(), gt_mask_2, seg)
        else:
            seg = torch.zeros(B, T, 200, 200, device=cfg.device)
            metric.update(pred3.clone(), gt3.clone(), gt_mask_2, seg)

    result = metric.compute()
    print("\n=== Raw per-step metrics ===")
    print("L2 per step (m)      :", result["L2"].detach().cpu().numpy())
    print("obj_col per step     :", result["obj_col"].detach().cpu().numpy())
    print("obj_box_col per step :", result["obj_box_col"].detach().cpu().numpy())

    summary = report_two_conventions(result, dt=cfg.dt)
    print(f"\n=== ST-P3 style (ADE — mean L2 over 0..Ns)  |  kb={kb} ===")
    print(f"L2   1s={summary['ST-P3_L2']['1s']:.3f} 2s={summary['ST-P3_L2']['2s']:.3f} "
          f"3s={summary['ST-P3_L2']['3s']:.3f} Avg={summary['ST-P3_L2']['Avg']:.3f}")
    if have_seg:
        print(f"Coll 1s={summary['ST-P3_Coll']['1s']:.3f} 2s={summary['ST-P3_Coll']['2s']:.3f} "
              f"3s={summary['ST-P3_Coll']['3s']:.3f} Avg={summary['ST-P3_Coll']['Avg']:.3f} (%)")
    else:
        print("Coll: -- (no seg on this split)")

    print(f"\n=== UniAD style (endpoint L2 at exactly Ns)  |  kb={kb} ===")
    print(f"L2   1s={summary['UniAD_L2']['1s']:.3f} 2s={summary['UniAD_L2']['2s']:.3f} "
          f"3s={summary['UniAD_L2']['3s']:.3f} Avg={summary['UniAD_L2']['Avg']:.3f}")
    if have_seg:
        print(f"Coll 1s={summary['UniAD_Coll']['1s']:.3f} 2s={summary['UniAD_Coll']['2s']:.3f} "
              f"3s={summary['UniAD_Coll']['3s']:.3f} Avg={summary['UniAD_Coll']['Avg']:.3f} (%)")
    else:
        print("Coll: -- (no seg on this split)")

    if args.dump_json is not None:
        summary["kb"] = kb
        with open(args.dump_json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
