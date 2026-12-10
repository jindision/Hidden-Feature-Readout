#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""评价指标：双口径。

位姿列序 [RX, RY, RZ, X, Y, Z]（deg, deg, deg, mm, mm, mm）

  e_theta : sqrt(ΣΔ角²)             度   （JCAM 包 compute_errors 口径）
  e_t     : sqrt(ΣΔxyz²)            mm   （JCAM 包 compute_errors 口径）
  err_index: sqrt(ΣΔ角² + Σ(Δxyz/10)²)  （训练工程 paramSensitivity.m:157 口径）
"""
import numpy as np

from . import frame as F

ANG = slice(0, 3)
POS = slice(3, 6)


def _pair(true, pred):
    t = np.atleast_2d(np.asarray(true, dtype=float))
    p = np.broadcast_to(np.asarray(pred, dtype=float), t.shape)
    return t, p


def _in_frame(t, p, frame):
    """按报告坐标口径换算真值与预测（同变换，误差物理含义不变）。"""
    if frame == "user":
        return F.to_user(t), F.to_user(p)
    if frame == "core":
        return t, p
    raise ValueError("frame must be 'core' or 'user'")


def e_theta(true, pred, frame="core"):
    t, p = _pair(true, pred)
    t, p = _in_frame(t, p, frame)
    d = t[:, ANG] - p[:, ANG]
    return np.sqrt(np.sum(d ** 2, axis=1))


def e_t(true, pred, frame="core"):
    t, p = _pair(true, pred)
    t, p = _in_frame(t, p, frame)
    d = t[:, POS] - p[:, POS]
    return np.sqrt(np.sum(d ** 2, axis=1))


def err_index(true, pred, frame="core"):
    t, p = _pair(true, pred)
    t, p = _in_frame(t, p, frame)
    d = t - p
    return np.sqrt(np.sum(d[:, ANG] ** 2, axis=1) + np.sum((d[:, POS] / 10.0) ** 2, axis=1))


def summarize(x, name=""):
    x = np.asarray(x, dtype=float)
    return {
        "name": name,
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std(ddof=1)) if x.size > 1 else 0.0,
        "p50": float(np.percentile(x, 50)),
        "p95": float(np.percentile(x, 95)),
        "p99": float(np.percentile(x, 99)),
        "max": float(x.max()),
    }


def full_report(true, pred, tag="", frame="core"):
    """一次算齐三套指标，返回扁平 dict 便于写 json。

    frame='user' 时先把真值与预测同时换算到使用方坐标再算（e_t 不变，
    e_theta 按使用方欧拉角统计）。
    """
    t, p = _pair(true, pred)
    t, p = _in_frame(t, p, frame)
    et, ep, ei = e_theta(t, p), e_t(t, p), err_index(t, p)
    out = {}
    for key, arr in (("e_theta", et), ("e_t", ep), ("err_index", ei)):
        s = summarize(arr, key)
        for k, v in s.items():
            if k == "name":
                continue
            out[f"{key}_{k}"] = v
    if tag:
        out["tag"] = tag
    return out
