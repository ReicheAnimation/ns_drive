"""Central config for nuscenes_ext. Values match the plan file.

Args are exposed via `argparse` in the training / eval entrypoints; this file
provides defaults and the dataclass they get merged into.
"""
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class NuscConfig:
    # === paths ===
    nusc_root: str = "/path/to/nuscenes"
    vision_root: str = "/path/to/vision/features"
    index_dir: str = "nuscenes_ext/index"
    save_dir: str = "training_log/nusc_diffusion_planner"

    # === horizons ===
    his_ts: int = 4       # past 2s @ 2Hz
    fut_ts: int = 6       # future 3s @ 2Hz
    dt: float = 0.5       # nuScenes sample interval [s]

    # === feature dims ===
    vision_num_tokens: int = 2016
    vision_dim: int = 1024
    ego_lcf_dim: int = 6         # [vx, vy, ax, ay, yaw_rate, kappa]
    n_command: int = 3            # STRAIGHT / LEFT / RIGHT

    # === model ===
    hidden_dim: int = 192
    num_heads: int = 6
    decoder_depth: int = 3
    decoder_drop_path_rate: float = 0.1
    diffusion_model_type: str = "x_start"

    # === training ===
    batch_size: int = 2048
    num_workers: int = 4
    train_epochs: int = 100
    warm_up_epoch: int = 5
    learning_rate: float = 5e-4
    seed: int = 3407
    use_ema: bool = True
    save_utd: int = 10             # save every N epochs
    ddp: bool = True
    port: str = "22323"
    device: str = "cuda"

    # === diffusion ===
    diffusion_steps: int = 10       # DPM-Solver++ multistep

    # === misc ===
    resume_model_path: Optional[str] = None
    limit_train: Optional[int] = None
    log_name: str = "nusc-diffusion-planner"

    # === derived (populated at runtime) ===
    # normalization for future trajectory (x, y): populated by build_index.py
    fut_mean: tuple = (0.0, 0.0)
    fut_std: tuple = (10.0, 3.0)
    hist_mean: tuple = (0.0, 0.0)
    hist_std: tuple = (10.0, 3.0)
    ego_lcf_mean: tuple = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    ego_lcf_std: tuple = (10.0, 1.0, 5.0, 1.0, 1.0, 1.0)

    def to_dict(self):
        return asdict(self)
