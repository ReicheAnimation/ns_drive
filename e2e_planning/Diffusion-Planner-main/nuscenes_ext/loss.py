"""nuScenes ego-only diffusion loss (masked)."""
import torch


def diffusion_loss(pred_dict: dict, model_type: str, fut_mask: torch.Tensor) -> torch.Tensor:
    """
    pred_dict: {'pred', 'x0', 'z', 'std', 't'}
    fut_mask:  (B, T)  1.0 = valid future frame, 0.0 = padded end-of-scene

    Returns scalar planning loss.
    """
    pred = pred_dict["pred"]         # (B, 1, 2*T)
    x0 = pred_dict["x0"]             # (B, 1, 2*T)
    z = pred_dict["z"]
    std = pred_dict["std"]

    B = pred.size(0)
    T = fut_mask.size(1)
    # (B, 1, 2*T) → (B, 1, T, 2) so we can multiply by (B, 1, T, 1) mask
    pred_r = pred.view(B, 1, T, 2)
    x0_r = x0.view(B, 1, T, 2)
    z_r = z.view(B, 1, T, 2)
    std_r = std.view(B, 1, 1, 1) if std.dim() <= 3 else std.view(B, 1, T, 1)

    if model_type == "x_start":
        per_step = (pred_r - x0_r) ** 2                   # (B, 1, T, 2)
    elif model_type == "score":
        per_step = (pred_r * std_r + z_r) ** 2
    else:
        raise ValueError(model_type)

    per_step = per_step.sum(dim=-1)                        # (B, 1, T)
    m = fut_mask.unsqueeze(1)                              # (B, 1, T)
    denom = m.sum().clamp_min(1.0)
    return (per_step * m).sum() / denom
