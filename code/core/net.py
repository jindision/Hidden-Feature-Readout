#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""网络前向与权重解析。

解析与前向逻辑逐行移植自交付包 MATLAB 实现（nnLoadWeights.m /
nnForward.m，历史溯源；本包为独立实现，不引用原工程）。

网络：6-32-64-64-32-6，全 tanh，前向 a@W+b
"""
import re
from pathlib import Path

import numpy as np

NORM_KEYS = ("ipt_lo", "ipt_span", "opt_span", "opt_sum")


# ---------------------------------------------------------------------------
# 资源定位：本包自包含，models\ 即唯一副本（与交付包逐字节同源）。
#   base = 04_算法 目录
# ---------------------------------------------------------------------------
def find_weights(base):
    """名义网络权重：随包 models/nominal_weights_v2.txt（缺失即报错，不外寻）。"""
    base = Path(base)
    local = base / "models" / "nominal_weights_v2.txt"
    if local.exists():
        return local
    raise FileNotFoundError(f"找不到名义网络权重（随包副本）: {local}")


def find_golden(base):
    """golden 自检向量。找不到返回 None（自检时跳过该项）。"""
    base = Path(base)
    local = base / "models" / "golden_v2.h"
    return local if local.exists() else None


def load_weights_txt(path):
    """解析 export_weights.m 导出的纯文本权重（等价 nnLoadWeights.m）。"""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()

    lines = []
    for ln in raw.splitlines():
        s = ln.strip()
        if s and not s.startswith("#"):
            lines.append(s)
    tok = " ".join(lines).split()

    W = {"W": {}, "b": {}, "shape": []}
    k = 0
    while k < len(tok):
        key = tok[k]
        k += 1
        if key == "nlayers":
            W["nlayers"] = int(tok[k]); k += 1
        elif key == "io":
            W["n_in"] = int(tok[k]); W["n_out"] = int(tok[k + 1]); k += 2
        elif key == "shape":
            W["shape"].append((int(tok[k]), int(tok[k + 1]))); k += 2
        elif key in NORM_KEYS:
            W[key] = np.array([float(x) for x in tok[k:k + 6]])
            k += 6
        else:
            n = int(tok[k]); k += 1
            v = np.array([float(x) for x in tok[k:k + n]]); k += n
            L = int(key[1:])
            if key[0] in "Ww":
                # MATLAB reshape 是列优先
                rows, cols = W["shape"][L - 1]
                W["W"][L] = v.reshape(rows, cols, order="F")
            elif key[0] in "Bb":
                W["b"][L] = v.reshape(1, -1)
            else:
                raise ValueError(f"未知权重键: {key}")
    assert len(W["W"]) == W["nlayers"], "权重层数与 nlayers 不符"
    return W


def forward(y, W):
    """[N,6] 杆长 mm -> [N,6] 位姿 (deg,deg,deg,mm,mm,mm)。"""
    a = np.atleast_2d(np.asarray(y, dtype=np.float64))
    a = 2.0 * (a - W["ipt_lo"]) / W["ipt_span"] - 1.0
    for L in range(1, W["nlayers"] + 1):
        a = np.tanh(a @ W["W"][L] + W["b"][L])
    return a * W["opt_span"] / 2.0 + W["opt_sum"] / 2.0


def parse_golden_h(path):
    """解析 golden_v2.h 里的自检向量 -> (legs[N,6], pose[N,6])。"""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        txt = f.read()

    def grab(name):
        m = re.search(name + r"\s*\[\s*(\d+)\s*\]\s*=\s*\{(.*?)\};", txt, re.S)
        if not m:
            raise ValueError(f"golden 头文件里找不到 {name}")
        n = int(m.group(1))
        vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?f?", m.group(2))
        arr = np.array([float(v.rstrip("f")) for v in vals])
        assert arr.size == n, f"{name}: 期望 {n} 个数，解析到 {arr.size}"
        return arr

    legs = grab("NN_GOLDEN_LEGS").reshape(-1, 6)
    pose = grab("NN_GOLDEN_POSE").reshape(-1, 6)
    assert legs.shape == pose.shape, "golden 输入输出行数不一致"
    return legs, pose
