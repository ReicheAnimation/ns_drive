"""One-time preprocessing.

For every nuScenes sample in v1.0-trainval and v1.0-test:
  * Split assignment via nuscenes.utils.splits (700/150/150 scenes).
  * Ego-LCF (LiDAR calibrated-sensor frame) history / future / cmd / lcf_feat.
    History/future geometry mirrors VAD's tools/data_converter/vad_nuscenes_converter.py
    :func:`_fill_trainval_infos` (lines 401-459).
  * Ego status ``[vx, vy, ax, ay, yaw_rate, kappa]`` sourced from the nuScenes
    CAN bus expansion (``pose`` for velocity/acceleration/yaw_rate, ``steeranglefeedback``
    for steering→curvature). Pose finite-differences serve as a fallback for the
    ~21 blacklisted scenes.
  * Per-future-timestep vehicle bbox metadata for BEV occupancy seg used by
    the collision metric (mirrors VAD/planner/metric_stp3.py::get_birds_eye_view_label).

Outputs
-------
    <index_dir>/train.pkl, val.pkl, test.pkl  — list[dict]
    <index_dir>/normalization.json            — training-set stats

Usage::
    python -m nuscenes_ext.build_index \
        --nusc_root /path/to/nuscenes \
        --vision_root /path/to/vision/features \
        --out_dir nuscenes_ext/index
"""
import argparse
import json
import math
import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np
from pyquaternion import Quaternion
from tqdm import tqdm

from nuscenes.can_bus.can_bus_api import NuScenesCanBus
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.splits import train, val, test as splits_test


HIS_TS = 4              # past 2s @ 2Hz (VAD default)
FUT_TS = 6              # future 3s @ 2Hz (VAD default)
DT = 0.5                # nuScenes sample interval [s]
CMD_STRAIGHT, CMD_LEFT, CMD_RIGHT = 0, 1, 2
WHEELBASE = 2.588       # Renault Zoe wheelbase (VAD line 501)


def quart_to_rpy(qua) -> Tuple[float, float, float]:
    """VAD's helper — returns (roll, pitch, yaw) from a quaternion list."""
    q = Quaternion(qua)
    yaw = math.atan2(
        2 * (q.w * q.z + q.x * q.y),
        1 - 2 * (q.y ** 2 + q.z ** 2),
    )
    pitch = math.asin(max(min(2 * (q.w * q.y - q.z * q.x), 1.0), -1.0))
    roll = math.atan2(
        2 * (q.w * q.x + q.y * q.z),
        1 - 2 * (q.x ** 2 + q.y ** 2),
    )
    return roll, pitch, yaw


def get_lidar_cs_and_pose(nusc: NuScenes, sample) -> Tuple[dict, dict, dict]:
    """Return (lidar_top sample_data record, pose_record, cs_record) for a sample."""
    sd_token = sample["data"]["LIDAR_TOP"]
    sd = nusc.get("sample_data", sd_token)
    pose = nusc.get("ego_pose", sd["ego_pose_token"])
    cs = nusc.get("calibrated_sensor", sd["calibrated_sensor_token"])
    return sd, pose, cs


def _global_to_lcf(points_xyz: np.ndarray, pose: dict, cs: dict) -> np.ndarray:
    """Transform Nx3 points from global to lidar calibrated-sensor frame.

    Verbatim math from VAD (converter lines 421-427, 444-450):
        p := p - pose.translation
        p := R(pose.rotation)^-1 @ p
        p := p - cs.translation
        p := R(cs.rotation)^-1 @ p
    """
    p = np.asarray(points_xyz, dtype=np.float64).copy()
    p = p - np.array(pose["translation"], dtype=np.float64)
    p = (Quaternion(pose["rotation"]).inverse.rotation_matrix @ p.T).T
    p = p - np.array(cs["translation"], dtype=np.float64)
    p = (Quaternion(cs["rotation"]).inverse.rotation_matrix @ p.T).T
    return p


def _global_yaw_to_lcf_yaw(global_yaw: float, pose: dict, cs: dict) -> float:
    """Rotate a heading from global into LCF frame."""
    _, _, ego_yaw = quart_to_rpy(pose["rotation"])
    _, _, cs_yaw = quart_to_rpy(cs["rotation"])
    return float(global_yaw - ego_yaw - cs_yaw)


def compute_ego_hist(nusc: NuScenes, sample: dict) -> np.ndarray:
    """Past HIS_TS+1 timestamps of ego translation in the CURRENT LCF frame,
    then converted to per-step offsets. Returns (HIS_TS, 2)."""
    _, cur_pose, cur_cs = get_lidar_cs_and_pose(nusc, sample)

    positions = np.zeros((HIS_TS + 1, 3), dtype=np.float64)
    diffs = np.zeros_like(positions)
    sample_cur = sample
    for i in range(HIS_TS, -1, -1):
        if sample_cur is not None:
            _, pose_i, _ = get_lidar_cs_and_pose(nusc, sample_cur)
            positions[i] = pose_i["translation"]
            has_next = sample_cur["next"] != ""
            has_prev = sample_cur["prev"] != ""
            if has_next:
                s_next = nusc.get("sample", sample_cur["next"])
                _, pose_n, _ = get_lidar_cs_and_pose(nusc, s_next)
                diffs[i] = np.array(pose_n["translation"]) - positions[i]
            sample_cur = nusc.get("sample", sample_cur["prev"]) if has_prev else None
        else:
            positions[i] = positions[i + 1] - diffs[i + 1]
            diffs[i] = diffs[i + 1]

    positions_lcf = _global_to_lcf(positions, cur_pose, cur_cs)
    offsets = positions_lcf[1:] - positions_lcf[:-1]  # (HIS_TS, 3)
    return offsets[:, :2].astype(np.float32)


def compute_ego_fut(nusc: NuScenes, sample: dict) -> Tuple[np.ndarray, np.ndarray, int]:
    """Future FUT_TS+1 timestamps of ego translation in the CURRENT LCF frame,
    per-step offsets, mask over the last FUT_TS steps, and command.
    Returns (fut (FUT_TS,2), mask (FUT_TS,), cmd int)."""
    _, cur_pose, cur_cs = get_lidar_cs_and_pose(nusc, sample)

    positions = np.zeros((FUT_TS + 1, 3), dtype=np.float64)
    mask = np.zeros((FUT_TS + 1,), dtype=np.float32)
    sample_cur = sample
    for i in range(FUT_TS + 1):
        _, pose_i, _ = get_lidar_cs_and_pose(nusc, sample_cur)
        positions[i] = pose_i["translation"]
        mask[i] = 1.0
        if sample_cur["next"] == "":
            positions[i + 1:] = positions[i]
            break
        sample_cur = nusc.get("sample", sample_cur["next"])

    positions_lcf = _global_to_lcf(positions, cur_pose, cur_cs)
    # command: use terminal LCF x offset from origin (VAD line 452-457)
    end_x = positions_lcf[-1, 0]
    if end_x >= 2.0:
        cmd = CMD_RIGHT
    elif end_x <= -2.0:
        cmd = CMD_LEFT
    else:
        cmd = CMD_STRAIGHT

    offsets = positions_lcf[1:] - positions_lcf[:-1]  # (FUT_TS, 3)
    return offsets[:, :2].astype(np.float32), mask[1:].astype(np.float32), cmd


def _locate_message(utimes: List[int], target: int) -> int:
    """Return index of the message with utime closest to `target` (bisect-like)."""
    i = int(np.searchsorted(utimes, target))
    if i == 0:
        return 0
    if i >= len(utimes):
        return len(utimes) - 1
    # pick nearer neighbor
    return i if abs(utimes[i] - target) < abs(utimes[i - 1] - target) else i - 1


def _fetch_pose_msg(canbus: Optional[NuScenesCanBus], scene_name: str, ref_utime: int):
    """Return the pose CAN message closest to `ref_utime`, or None."""
    if canbus is None:
        return None
    try:
        msgs = canbus.get_messages(scene_name, "pose")
    except Exception:
        return None
    if not msgs:
        return None
    utimes = [m["utime"] for m in msgs]
    return msgs[_locate_message(utimes, ref_utime)]


def _fetch_steer_msg(canbus: Optional[NuScenesCanBus], scene_name: str, ref_utime: int):
    if canbus is None:
        return None
    try:
        msgs = canbus.get_messages(scene_name, "steeranglefeedback")
    except Exception:
        return None
    if not msgs:
        return None
    utimes = [m["utime"] for m in msgs]
    return msgs[_locate_message(utimes, ref_utime)]


def compute_ego_lcf_feat(
    nusc: NuScenes,
    sample: dict,
    canbus: Optional[NuScenesCanBus],
    scene_name: str,
    map_location: str,
) -> np.ndarray:
    """[vx, vy, ax, ay, yaw_rate, kappa].

    Primary source: nuScenes CAN bus expansion.
        * ``pose`` message → ``vel`` (m/s in ego frame, x=fwd, y=left),
          ``accel`` (m/s² ego frame), ``rotation_rate`` (rad/s, z-comp = yaw_rate)
        * ``steeranglefeedback.value`` (radians) → curvature κ = 2·steering / wheelbase
          (VAD line 501; sign flipped in Singapore, VAD lines 498-500).

    Fallback (blacklisted scenes): pose finite differences over adjacent samples,
    which is what VAD does in its `except` branch.
    """
    _, cur_pose, _ = get_lidar_cs_and_pose(nusc, sample)
    ref_utime = int(sample["timestamp"])

    pose_msg = _fetch_pose_msg(canbus, scene_name, ref_utime)
    steer_msg = _fetch_steer_msg(canbus, scene_name, ref_utime)

    if pose_msg is not None:
        vel = pose_msg["vel"]                 # length-3 [vx_body, vy_body, vz_body]
        accel = pose_msg["accel"]             # length-3
        rr = pose_msg["rotation_rate"]        # length-3, z = yaw_rate
        vx, vy = float(vel[0]), float(vel[1])
        ax, ay = float(accel[0]), float(accel[1])
        yaw_rate = float(rr[2])
    else:
        # Pose finite-diff fallback (identical shape to VAD's `except` branch)
        _, _, ego_yaw = quart_to_rpy(cur_pose["rotation"])
        ego_pos = np.array(cur_pose["translation"], dtype=np.float64)
        prev_pose = None
        next_pose = None
        if sample["prev"] != "":
            _, prev_pose, _ = get_lidar_cs_and_pose(nusc, nusc.get("sample", sample["prev"]))
        if sample["next"] != "":
            _, next_pose, _ = get_lidar_cs_and_pose(nusc, nusc.get("sample", sample["next"]))
        if prev_pose is not None:
            _, _, yaw_prev = quart_to_rpy(prev_pose["rotation"])
            pos_prev = np.array(prev_pose["translation"], dtype=np.float64)
            v_mag = float(np.linalg.norm(ego_pos[:2] - pos_prev[:2]) / DT)
            yaw_rate = (ego_yaw - yaw_prev) / DT
        elif next_pose is not None:
            _, _, yaw_next = quart_to_rpy(next_pose["rotation"])
            pos_next = np.array(next_pose["translation"], dtype=np.float64)
            v_mag = float(np.linalg.norm(pos_next[:2] - ego_pos[:2]) / DT)
            yaw_rate = (yaw_next - ego_yaw) / DT
        else:
            v_mag, yaw_rate = 0.0, 0.0
        vx = v_mag * math.cos(ego_yaw + math.pi / 2)
        vy = v_mag * math.sin(ego_yaw + math.pi / 2)
        if prev_pose is not None and next_pose is not None:
            pos_prev = np.array(prev_pose["translation"], dtype=np.float64)
            pos_next = np.array(next_pose["translation"], dtype=np.float64)
            v0 = (ego_pos[:2] - pos_prev[:2]) / DT
            v1 = (pos_next[:2] - ego_pos[:2]) / DT
            ax_g, ay_g = ((v1 - v0) / DT).tolist()
            ax, ay = float(ax_g), float(ay_g)
        else:
            ax, ay = 0.0, 0.0

    if steer_msg is not None:
        steer = float(steer_msg["value"])
        # Singapore = left-hand traffic → flip sign, matching VAD lines 498-500
        if map_location.startswith("singapore"):
            steer = -steer
        kappa = 2.0 * steer / WHEELBASE
    else:
        kappa = 0.0

    return np.array([vx, vy, ax, ay, yaw_rate, kappa], dtype=np.float32)


def compute_seg_meta(nusc: NuScenes, sample: dict) -> List[List[Tuple[float, float, float, float, float]]]:
    """For each of FUT_TS future timesteps, collect [(x_lcf, y_lcf, yaw_lcf, length, width)]
    for every VEHICLE annotation in that future sample, transformed to CURRENT LCF frame.

    Match VAD's category_index['vehicle'] = [14..23] which correspond to nuScenes
    category names starting with 'vehicle.'.
    """
    _, cur_pose, cur_cs = get_lidar_cs_and_pose(nusc, sample)

    # Collect the FUT_TS future samples (walk .next)
    future_samples = []
    sample_cur = sample
    for _ in range(FUT_TS):
        if sample_cur["next"] == "":
            future_samples.append(None)
            continue
        sample_cur = nusc.get("sample", sample_cur["next"])
        future_samples.append(sample_cur)

    seg_meta: List[List[Tuple[float, float, float, float, float]]] = []
    for f_sample in future_samples:
        boxes: List[Tuple[float, float, float, float, float]] = []
        if f_sample is not None:
            for ann_token in f_sample["anns"]:
                ann = nusc.get("sample_annotation", ann_token)
                cat = ann["category_name"]
                if not cat.startswith("vehicle."):
                    continue
                # box center in world → current-sample LCF
                center_world = np.array(ann["translation"], dtype=np.float64).reshape(1, 3)
                center_lcf = _global_to_lcf(center_world, cur_pose, cur_cs)[0]
                # yaw
                _, _, yaw_g = quart_to_rpy(ann["rotation"])
                yaw_lcf = _global_yaw_to_lcf_yaw(yaw_g, cur_pose, cur_cs)
                # size: nuScenes stores [w, l, h]; we want (length, width)
                w, l, _ = ann["size"]
                boxes.append((float(center_lcf[0]), float(center_lcf[1]),
                              float(yaw_lcf), float(l), float(w)))
        seg_meta.append(boxes)
    return seg_meta


def process_version(nusc: NuScenes, version: str, vision_root: str,
                    canbus: Optional[NuScenesCanBus],
                    train_scenes: set, val_scenes: set, test_scenes: set,
                    verbose: bool = True) -> Tuple[List[dict], List[dict], List[dict]]:
    train_out, val_out, test_out = [], [], []
    version_vision_dir = os.path.join(vision_root, version)
    for sample in tqdm(nusc.sample, desc=f"process {version}", disable=not verbose):
        scene_token = sample["scene_token"]
        scene = nusc.get("scene", scene_token)
        scene_name = scene["name"]

        # map_location — needed for the singapore steering-flip in canbus lookup
        log = nusc.get("log", scene["log_token"])
        map_location = log["location"]

        vpath = os.path.join(version_vision_dir, f"{sample['token']}.pt")
        if not os.path.isfile(vpath):
            raise FileNotFoundError(vpath)

        try:
            hist = compute_ego_hist(nusc, sample)
            fut, mask, cmd = compute_ego_fut(nusc, sample)
            lcf_feat = compute_ego_lcf_feat(nusc, sample, canbus, scene_name, map_location)
            seg_meta = compute_seg_meta(nusc, sample)
        except Exception as e:
            raise RuntimeError(f"Failed to index {sample['token']}") from e

        record = {
            "sample_token": sample["token"],
            "scene_token": scene_token,
            "scene_name": scene_name,
            "vision_path": vpath,
            "ego_hist": hist,          # (4, 2)  offsets in LCF
            "ego_fut": fut,             # (6, 2)  offsets in LCF
            "ego_fut_mask": mask,       # (6,)
            "cmd": int(cmd),
            "ego_lcf_feat": lcf_feat,   # (6,)
            "seg_meta": seg_meta,       # list len 6, list of (x,y,yaw,l,w)
        }

        if scene_name in train_scenes:
            train_out.append(record)
        elif scene_name in val_scenes:
            val_out.append(record)
        elif scene_name in test_scenes:
            test_out.append(record)
        else:
            raise ValueError(f"Unknown official scene: {scene_name}")
    return train_out, val_out, test_out


def dump_pkl(records: List[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)


def compute_normalization(train_records: List[dict]) -> Dict[str, Tuple[List[float], List[float]]]:
    """Compute mean/std over the training records for x_start, ego_hist and ego_lcf_feat.

    x_start is the CUMSUM of ego_fut offsets (the actual absolute future position in LCF),
    which is what we noise-and-denoise. Store per-timestep-independent stats (single mean/std
    for x, y each) matching Diffusion-Planner's normalization.json format.
    """
    fut_all = np.concatenate([np.cumsum(r["ego_fut"], axis=0)[r["ego_fut_mask"] > 0]
                              for r in train_records], axis=0)  # (N, 2)
    hist_all = np.concatenate([r["ego_hist"] for r in train_records], axis=0)  # (N, 2)
    lcf_all = np.stack([r["ego_lcf_feat"] for r in train_records], axis=0)  # (N, 6)

    def stats(a: np.ndarray) -> Tuple[List[float], List[float]]:
        m = a.mean(axis=0)
        s = a.std(axis=0)
        s = np.where(s < 1e-3, 1.0, s)  # guard against constant channels
        return m.tolist(), s.tolist()

    fut_mean, fut_std = stats(fut_all)
    hist_mean, hist_std = stats(hist_all)
    lcf_mean, lcf_std = stats(lcf_all)
    return {
        "fut": {"mean": fut_mean, "std": fut_std},
        "hist": {"mean": hist_mean, "std": hist_std},
        "ego_lcf_feat": {"mean": lcf_mean, "std": lcf_std},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nusc_root", required=True)
    parser.add_argument("--vision_root", required=True)
    parser.add_argument("--canbus_root", default=None,
                        help="Path containing the `can_bus/` folder (default: same as --nusc_root).")
    parser.add_argument("--out_dir", default="nuscenes_ext/index")
    parser.add_argument("--trainval_only", action="store_true", help="Skip the optional nuScenes test release")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    train_scenes = set(train)
    val_scenes = set(val)
    test_scenes = set(splits_test)
    print(f"Splits — train: {len(train_scenes)} scenes, val: {len(val_scenes)}, test: {len(test_scenes)}")

    canbus_root = args.canbus_root or args.nusc_root
    canbus = None
    canbus_dir = os.path.join(canbus_root, "can_bus")
    if os.path.isdir(canbus_dir) and any(fn.endswith(".json") for fn in os.listdir(canbus_dir)):
        canbus = NuScenesCanBus(dataroot=canbus_root)
        print(f"CAN bus expansion loaded from {canbus_dir}")
    else:
        print(f"[warn] can_bus not found under {canbus_dir}; falling back to pose finite-diff")

    all_train, all_val, all_test = [], [], []
    versions = ["v1.0-trainval"] if args.trainval_only else ["v1.0-trainval", "v1.0-test"]
    for version in versions:
        nusc = NuScenes(version=version, dataroot=args.nusc_root, verbose=args.verbose)
        tr, va, te = process_version(nusc, version, args.vision_root, canbus,
                                     train_scenes, val_scenes, test_scenes,
                                     verbose=args.verbose)
        all_train.extend(tr)
        all_val.extend(va)
        all_test.extend(te)

    print(f"Emitting: train={len(all_train)}, val={len(all_val)}, test={len(all_test)}")
    if not all_train or not all_val:
        raise ValueError("Empty train or validation index. Check vision_root and nuScenes metadata.")
    dump_pkl(all_train, os.path.join(args.out_dir, "train.pkl"))
    dump_pkl(all_val, os.path.join(args.out_dir, "val.pkl"))
    dump_pkl(all_test, os.path.join(args.out_dir, "test.pkl"))

    norm = compute_normalization(all_train)
    with open(os.path.join(args.out_dir, "normalization.json"), "w") as f:
        json.dump(norm, f, indent=2)
    print(f"Normalization: {norm}")

    # command distribution sanity check
    from collections import Counter
    c = Counter(r["cmd"] for r in all_train)
    total = sum(c.values())
    print(f"Train cmd dist: STRAIGHT={c[0]/total:.3f} LEFT={c[1]/total:.3f} RIGHT={c[2]/total:.3f}")


if __name__ == "__main__":
    main()
