#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""region.py — 00_common — 统一工作空间分区评价（补充实验建议书 3.1/3.2）。

约定
  · 分区阈值只算一次（用固定的 10 台平台 × 5000 个测试位姿真值），之后所有方法、所有消融共用同一份；
    任何方法不得单独计算四分位。
  · 两个一维分区：r = ||[X,Y,Z]||（mm）、a = ||[RX,RY,RZ]||（deg）；各分 4 箱，另报前 10% 边界。
  · 4×4 联合分箱也用同一组 r/a 分位边界。
  · 指标：e_theta（deg）、e_R（旋转测地角，deg）、e_t（mm）、err_index（综合）。
"""
import json
from pathlib import Path

import numpy as np

QUARTS = (25, 50, 75)
BOUND_PCT = 90
METRICS = ("e_theta", "e_R", "e_t", "err")


def rotmats(P):
    """位姿 -> 旋转矩阵，写法与 04_算法/core/geometry.forward_lengths 相同。"""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    c1, s1 = np.cos(np.deg2rad(P[:, 0])), np.sin(np.deg2rad(P[:, 0]))
    c2, s2 = np.cos(np.deg2rad(P[:, 1])), np.sin(np.deg2rad(P[:, 1]))
    c3, s3 = np.cos(np.deg2rad(P[:, 2])), np.sin(np.deg2rad(P[:, 2]))
    R = np.empty((len(P), 3, 3))
    R[:, 0, 0] = c2 * c3
    R[:, 0, 1] = c2 * s3
    R[:, 0, 2] = s2
    R[:, 1, 0] = s1 * s2 * c3 - c1 * s3
    R[:, 1, 1] = c1 * c3 + s1 * s2 * s3
    R[:, 1, 2] = -s1 * c2
    R[:, 2, 0] = -c1 * s2 * c3 - s1 * s3
    R[:, 2, 1] = s1 * c3 - c1 * s2 * s3
    R[:, 2, 2] = c1 * c2
    return R


def geodesic_deg(P_true, P_pred):
    """e_R = arccos((tr(R_gt^T R_pred) - 1)/2)，度。用逐元素乘算 trace（本机 einsum 对转置视图有误）。"""
    Ra, Rb = rotmats(P_true), rotmats(P_pred)
    tr = np.sum(Ra * Rb, axis=(1, 2))
    return np.degrees(np.arccos(np.clip((tr - 1.0) / 2.0, -1.0, 1.0)))


def per_pose(P_true, P_pred):
    """逐位姿四项误差：e_theta、e_R、e_t、err_index。"""
    t = np.atleast_2d(np.asarray(P_true, dtype=float))
    p = np.atleast_2d(np.asarray(P_pred, dtype=float))
    d = t - p
    e_theta = np.sqrt(np.sum(d[:, :3] ** 2, axis=1))
    e_t = np.sqrt(np.sum(d[:, 3:6] ** 2, axis=1))
    err = np.sqrt(np.sum(d[:, :3] ** 2, axis=1) + np.sum((d[:, 3:6] / 10.0) ** 2, axis=1))
    return {"e_theta": e_theta, "e_R": geodesic_deg(t, p), "e_t": e_t, "err": err}


def coordinates(P):
    P = np.atleast_2d(np.asarray(P, dtype=float))
    return np.linalg.norm(P[:, 3:6], axis=1), np.linalg.norm(P[:, :3], axis=1)


def thresholds(P_pool, path=None):
    """用固定测试集的真值位姿算全局阈值；写入 path（若有）。"""
    r, a = coordinates(P_pool)
    r_edges = [float(x) for x in np.percentile(r, (0, *QUARTS, 100))]
    a_edges = [float(x) for x in np.percentile(a, (0, *QUARTS, 100))]
    out = {
        "n_poses": int(len(r)),
        "r_edges": r_edges,
        "a_edges": a_edges,
        "r_bound": float(np.percentile(r, BOUND_PCT)),
        "a_bound": float(np.percentile(a, BOUND_PCT)),
        "quantiles": list(QUARTS),
        "bound_percentile": BOUND_PCT,
        "note": "阈值由固定的 10 台平台 × 5000 测试位姿真值一次算定，所有方法共用。",
    }
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


def _mask_bin(v, lo, hi, left_open):
    return (v > lo) & (v <= hi) if left_open else (v >= lo) & (v <= hi)


def _stats(sel, arrays):
    n = int(np.sum(sel))
    row = {"n": n}
    for k in METRICS:
        x = arrays[k][sel]
        row[k] = {"mean": float(x.mean()) if n else None,
                  "p95": float(np.percentile(x, 95)) if n else None}
    return row


def region_table(P_true, P_pred, th):
    """返回 {r1..r4, r_bound, a1..a4, a_bound}，每区含四项指标的均值与 P95 及样本数。"""
    et = per_pose(P_true, P_pred)
    r, a = coordinates(P_true)
    out = {}
    for i in range(4):
        sel = _mask_bin(r, th["r_edges"][i], th["r_edges"][i + 1], left_open=i > 0)
        out[f"r{i + 1}"] = {**_stats(sel, et),
                            "range": [th["r_edges"][i], th["r_edges"][i + 1]]}
    sel = r >= th["r_bound"]
    out["r_bound"] = {**_stats(sel, et), "range": [th["r_bound"], None]}
    for i in range(4):
        sel = _mask_bin(a, th["a_edges"][i], th["a_edges"][i + 1], left_open=i > 0)
        out[f"a{i + 1}"] = {**_stats(sel, et),
                            "range": [th["a_edges"][i], th["a_edges"][i + 1]]}
    sel = a >= th["a_bound"]
    out["a_bound"] = {**_stats(sel, et), "range": [th["a_bound"], None]}
    return out


def joint_table(P_true, P_pred, th, metric="err"):
    """4×4 联合分箱：返回均值矩阵与计数矩阵（r 为行、a 为列）。"""
    et = per_pose(P_true, P_pred)
    r, a = coordinates(P_true)
    mean = np.full((4, 4), np.nan)
    count = np.zeros((4, 4), dtype=int)
    for i in range(4):
        ri = _mask_bin(r, th["r_edges"][i], th["r_edges"][i + 1], left_open=i > 0)
        for j in range(4):
            aj = _mask_bin(a, th["a_edges"][j], th["a_edges"][j + 1], left_open=j > 0)
            sel = ri & aj
            count[i, j] = int(sel.sum())
            if count[i, j]:
                mean[i, j] = float(et[metric][sel].mean())
    return {"mean": mean.tolist(), "count": count.tolist(), "metric": metric}


def bootstrap_diff(per_machine_a, per_machine_b, n_boot=4000, seed=0):
    """以平台为聚类单位的配对 Bootstrap：返回 (均值差, 2.5% 分位, 97.5% 分位)。a-b。"""
    a = np.asarray(per_machine_a, dtype=float)
    b = np.asarray(per_machine_b, dtype=float)
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))