"""Rasterize per-sample seg_meta into a (n_future, 200, 200) BEV occupancy tensor,
then wrap `PlanningMetric` from `uniad_planning_metrics.py` (already dumped in the
project root) so we can plug our (B, 6, 2) predictions in.

Rasterization is verbatim from VAD/planner/metric_stp3.py::_get_poly_region_in_image.

BEV convention (matches ST-P3 & UniAD PlanningMetric):
    * X: forward, Y: sides
    * dx = 0.5, bx = -49.75  → 200×200 grid
    * segmentation is indexed as segmentation[t, y_idx, x_idx] to match how
      PlanningMetric.evaluate_single_coll queries it after its internal x/y flip.
"""
import os
import sys
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import torch


BEV_XBOUND = (-50.0, 50.0, 0.5)
BEV_YBOUND = (-50.0, 50.0, 0.5)
BEV_ZBOUND = (-10.0, 10.0, 20.0)
BEV_H = 200
BEV_W = 200
BEV_RES = np.array([0.5, 0.5])
BEV_START = np.array([-50.0 + 0.25, -50.0 + 0.25])   # bx (2,) matches PlanningMetric


def _project_polygon(x, y, yaw, length, width):
    """Return the four corners of a rotated bbox rasterized into (row, col) grid.

    Note: the ST-P3/UniAD PlanningMetric internally does:
        pts[:, [0, 1]] = pts[:, [1, 0]]
        r_idx = ((yy - bx[0]) / dx[0]).long()   -> along Y (rows)
        c_idx = ((xx - bx[1]) / dx[1]).long()   -> along X (cols)
    So its `segmentation[t, r, c]` uses r=Y, c=X. We match that convention.
    """
    corners_local = np.array([
        [ length / 2,  width / 2],
        [ length / 2, -width / 2],
        [-length / 2, -width / 2],
        [-length / 2,  width / 2],
    ], dtype=np.float64)
    R = np.array([[np.cos(yaw), -np.sin(yaw)],
                  [np.sin(yaw),  np.cos(yaw)]], dtype=np.float64)
    corners_lcf = (R @ corners_local.T).T + np.array([x, y], dtype=np.float64)  # (4, 2)
    # LCF (X_forward, Y_left) → grid (row=Y_idx, col=X_idx)
    col_x = ((corners_lcf[:, 0] - BEV_START[0]) / BEV_RES[0]).round().astype(np.int32)
    row_y = ((corners_lcf[:, 1] - BEV_START[1]) / BEV_RES[1]).round().astype(np.int32)
    poly = np.stack([col_x, row_y], axis=-1)  # cv2 wants (x=col, y=row) tuples
    return poly


def build_seg_from_meta(seg_meta: Sequence[Sequence[Tuple[float, float, float, float, float]]]) -> torch.Tensor:
    """seg_meta[t] = list of (x, y, yaw, length, width) in current-sample LCF frame."""
    T = len(seg_meta)
    seg = np.zeros((T, BEV_H, BEV_W), dtype=np.uint8)
    for t, boxes in enumerate(seg_meta):
        for (x, y, yaw, length, width) in boxes:
            poly = _project_polygon(x, y, yaw, length, width)
            cv2.fillPoly(seg[t], [poly.astype(np.int32)], 1)
    return torch.from_numpy(seg.astype(np.float32))


# --- wrap the dumped PlanningMetric -----------------------------------------

def _shim_pl_metrics():
    """The dumped `uniad_planning_metrics.py` imports `pytorch_lightning.metrics.metric`
    which was removed in modern PL (moved to torchmetrics). Shim it in-process."""
    import types
    import pytorch_lightning as pl
    if not hasattr(pl, "metrics"):
        stub = types.ModuleType("pytorch_lightning.metrics")
        stub_metric = types.ModuleType("pytorch_lightning.metrics.metric")
        from torchmetrics import Metric as _Metric

        class _CompatMetric(_Metric):
            """Accept the legacy `compute_on_step` kwarg silently."""
            def __init__(self, compute_on_step: bool = False, **kwargs):
                super().__init__(**kwargs)

        stub_metric.Metric = _CompatMetric
        stub.metric = stub_metric
        sys.modules["pytorch_lightning.metrics"] = stub
        sys.modules["pytorch_lightning.metrics.metric"] = stub_metric
        pl.metrics = stub


def _shim_occ_head_plugin():
    """The dumped uniad file relative-imports `..occ_head_plugin` for two helpers.
    Rehydrate them from the pure-torch definitions in ST-P3."""
    import types
    import torch as _t

    def gen_dx_bx(xbound, ybound, zbound):
        dx = _t.tensor([row[2] for row in [xbound, ybound, zbound]])
        bx = _t.tensor([row[0] + row[2] / 2.0 for row in [xbound, ybound, zbound]])
        nx = _t.tensor([(row[1] - row[0]) / row[2] for row in [xbound, ybound, zbound]], dtype=_t.long)
        return dx, bx, nx

    def calculate_birds_eye_view_parameters(xb, yb, zb):
        res = _t.tensor([row[2] for row in [xb, yb, zb]])
        start = _t.tensor([row[0] + row[2] / 2.0 for row in [xb, yb, zb]])
        dim = _t.tensor([(row[1] - row[0]) / row[2] for row in [xb, yb, zb]], dtype=_t.long)
        return res, start, dim

    stub = types.ModuleType("occ_head_plugin")
    stub.gen_dx_bx = gen_dx_bx
    stub.calculate_birds_eye_view_parameters = calculate_birds_eye_view_parameters
    sys.modules["occ_head_plugin"] = stub


def _import_dumped_metric():
    """Import the `uniad_planning_metrics.py` sitting at the project root
    (i.e. two directories above this file)."""
    _shim_pl_metrics()
    _shim_occ_head_plugin()
    here = os.path.dirname(os.path.abspath(__file__))
    proj_root = os.path.abspath(os.path.join(here, "..", ".."))  # e2e_planning/
    if proj_root not in sys.path:
        sys.path.insert(0, proj_root)
    # Rewrite the relative `from ..occ_head_plugin import ...` to an absolute one.
    src_path = os.path.join(proj_root, "uniad_planning_metrics.py")
    with open(src_path) as f:
        src = f.read()
    src = src.replace(
        "from ..occ_head_plugin import calculate_birds_eye_view_parameters, gen_dx_bx",
        "from occ_head_plugin import calculate_birds_eye_view_parameters, gen_dx_bx",
    )
    ns = {"__name__": "_uniad_planning_metrics_shim", "__file__": src_path}
    exec(compile(src, src_path, "exec"), ns)
    return ns["PlanningMetric"]


def make_planning_metric(n_future: int = 6):
    PlanningMetric = _import_dumped_metric()
    return PlanningMetric(n_future=n_future, compute_on_step=False)


def report_two_conventions(metric_out: dict, dt: float = 0.5):
    """Given `PlanningMetric.compute()` output — {'obj_col', 'obj_box_col', 'L2'}
    each shape (n_future,) — return a dict with ST-P3 + UniAD style summaries at 1s/2s/3s.

    ST-P3 (VAD/planner/metric_stp3.py::compute_L2): ADE-style — mean L2 over ALL frames
    from 0 up to Ns.
    UniAD (UniAD/.../planning_metrics.py::compute_L2 + reporting): endpoint-style — the
    per-step L2 at exactly Ns.
    See project README / plan file for the source-code citations.
    """
    L2 = metric_out["L2"].detach().cpu().numpy()
    coll = metric_out["obj_box_col"].detach().cpu().numpy() * 100.0  # to percent

    horizons = [1.0, 2.0, 3.0]
    idxs = [int(round(h / dt)) - 1 for h in horizons]  # 0.5s→0, 1s→1, 1.5s→2, 2s→3, 2.5s→4, 3s→5

    def endpoint(arr):
        # UniAD style: value at exactly Ns (single index into the per-step array)
        return {f"{h:g}s": float(arr[i]) for h, i in zip(horizons, idxs)}

    def ade(arr):
        # ST-P3 style: mean over frames [0..idx] inclusive
        return {f"{h:g}s": float(arr[: i + 1].mean()) for h, i in zip(horizons, idxs)}

    stp3_l2 = ade(L2); stp3_l2["Avg"] = float(np.mean(list(stp3_l2.values())))
    stp3_col = ade(coll); stp3_col["Avg"] = float(np.mean(list(stp3_col.values())))
    uniad_l2 = endpoint(L2); uniad_l2["Avg"] = float(np.mean(list(uniad_l2.values())))
    uniad_col = endpoint(coll); uniad_col["Avg"] = float(np.mean(list(uniad_col.values())))
    return {"ST-P3_L2": stp3_l2, "ST-P3_Coll": stp3_col,
            "UniAD_L2": uniad_l2, "UniAD_Coll": uniad_col}
