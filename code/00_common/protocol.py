#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""protocol.py — 00_common — 对比实验共用协议：所有算法用同一张考卷。

单一事实来源：机构、位姿、杆长、误差口径、几何全部来自 04_算法，这里不复制一份。
任何算法只要实现 predict(lengths[N,6]) -> poses[N,6]（[RX,RY,RZ,X,Y,Z]），
接到 evaluate() 上就能得到与其他算法同口径的结果。

位姿列序
    对外（本文件、results/*.json、论文）：[RX,RY,RZ,X,Y,Z]，deg,deg,deg,mm,mm,mm
    旧 JCAM 基线内部：[X,Y,Z,RX,RY,RZ]——在各自子文件夹的 run.py 里换列，不污染协议
    两边正解逐位一致（max|ΔL| = 0），只差列序。

两张考卷
    evaluate()    失配考卷：10 台扰动机构 × 5000 位姿，所有方法同台
    nominal_fit() 名义考卷：名义结构上的拟合误差，学习类方法各自考，题外见 fit_set()
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# code/00_common/ -> code/；code/ 内含 core/、solve.py、models/ 与 modules/
ALGO = HERE.parent
if str(ALGO) not in sys.path:
    sys.path.insert(0, str(ALGO))

from core import geometry as G  # noqa: E402
from core import metrics as M   # noqa: E402
from solve import (SEED, EVAL_N_MACHINES, EVAL_N_POSES, EVAL_REF_POOL, EVAL_N_REF,  # noqa: E402
                   build_test_machines)

# v2 台型常量（与 04_算法/core/geometry.PRESET_V2 一致；基线训练用）
L_MIN, L_MAX = 779.0, 860.0                       # 杆长量程 [mm]

PROTOCOL = {
    "machines": f"{EVAL_N_MACHINES} 台扰动机构，几何参数 ±1%（Cen_X/Cen_Y ±1 mm），H_iron 固定",
    "poses_per_machine": EVAL_N_POSES,
    "reference_points": EVAL_N_REF,
    "rod_noise_mm": 0.0,
    "seed": SEED,
    "pose_order": "[RX,RY,RZ,X,Y,Z]",
    "units": "deg,deg,deg,mm,mm,mm",
    "metrics": "core/metrics.py: e_theta=√ΣΔang², e_t=√ΣΔxyz², err_index=√(ΣΔang²+Σ(Δxyz/10)²)",
    "source": "code/solve.py (build_test_machines, seed " + str(SEED) + ")",
}

def load_machines():
    """与 04_算法 main_eval 完全相同的 10 台扰动机构（同种子、同位姿）。"""
    return build_test_machines(EVAL_N_POSES, n_mach=EVAL_N_MACHINES)

def ref_indices(i):
    """第 i 台机器用于适配/标定的参考点下标（与 main_eval 同种子）。"""
    return np.random.default_rng(SEED + 30000 + i).choice(EVAL_REF_POOL, EVAL_N_REF,
                                                          replace=False)

def normalize_rods(L):
    """基线输入预处理：(L - L_MIN)/(L_MAX - L_MIN)，裁到 [0,1]（旧 JCAM 口径）。"""
    return np.clip((L - L_MIN) / (L_MAX - L_MIN), 0.0, 1.0)

def sample_training_poses(n, rng):
    """基线训练集：名义几何工作空间内均匀采样合法位姿（杆长在 [779,860] 内）。

    返回 [n,6]，列序 [RX,RY,RZ,X,Y,Z]（与 04_算法 相同）。
    """
    geo = G.build_geometry(G.PRESET_V2)
    return G.sample_valid_poses(geo, n, rng)

def forward_lengths(P, params=None):
    """正解：位姿 [N,6] [RX,RY,RZ,X,Y,Z] -> 杆长 [N,6]。params 省略 = 名义几何。"""
    g = G.build_geometry(params if params is not None else G.PRESET_V2)
    return G.forward_lengths(P, g)

def to_baseline_order(P):
    """[RX,RY,RZ,X,Y,Z] -> [X,Y,Z,RX,RY,RZ]（旧 JCAM 基线内部列序）。"""
    return np.hstack([P[:, 3:6], P[:, 0:3]])

def from_baseline_order(P):
    """[X,Y,Z,RX,RY,RZ] -> [RX,RY,RZ,X,Y,Z]。"""
    return np.hstack([P[:, 3:6], P[:, 0:3]])

def score(P_true, P_pred, frame="core"):
    """core/metrics.py 口径：均值 + P95。frame='user' 时按使用方坐标统计。"""
    et = M.e_theta(P_true, P_pred, frame=frame)
    ep = M.e_t(P_true, P_pred, frame=frame)
    ei = M.err_index(P_true, P_pred, frame=frame)
    return {
        "e_theta_mean": float(et.mean()), "e_theta_p95": float(np.percentile(et, 95)),
        "e_t_mean": float(ep.mean()), "e_t_p95": float(np.percentile(ep, 95)),
        "err_index_mean": float(ei.mean()), "err_index_p95": float(np.percentile(ei, 95)),
    }


# ---- 名义拟合集：学习类方法"自己那张考卷" ----
# 名义结构上训练的方法在名义结构上的误差，与失配考卷（10 台扰动机构）分开报。
# 所有方法共用同一套题外位姿；训练/验证集由各自的采样种子生成，与它不相交。
N_FIT, FIT_SEED = 20_000, 20261124
_FIT = None


def fit_set():
    """返回 (L_norm[N,6] float32, poses[N,6])，位姿列序 [RX,RY,RZ,X,Y,Z]。"""
    global _FIT
    if _FIT is None:
        poses = sample_training_poses(N_FIT, np.random.default_rng(FIT_SEED))
        _FIT = (normalize_rods(forward_lengths(poses)).astype(np.float32), poses)
    return _FIT


def nominal_fit(predict):
    """名义结构拟合误差（score 口径）。predict(L_norm[N,6]) -> [N,6]，对外列序。"""
    L, poses = fit_set()
    pred = np.concatenate([np.atleast_2d(predict(L[i:i + 4096])) for i in range(0, len(L), 4096)])
    return score(poses, pred)

def evaluate(name, predict_fn, source, notes=""):
    """统一评估：对 10 台机构的全部位姿调 predict_fn(L)->[N,6][RX,RY,RZ,X,Y,Z]，汇总。

    predict_fn(L, machine_index) 可选接收机器序号（能适配的算法用参考点；不能的忽略）。
    """
    machines = load_machines()
    per_machine, all_et, all_ep, all_ei = [], [], [], []
    for i, m in enumerate(machines):
        try:
            pred = predict_fn(m["L"], i)
        except TypeError:
            pred = predict_fn(m["L"])
        pred = np.atleast_2d(np.asarray(pred, dtype=float))
        if pred.shape != m["P"].shape:
            raise ValueError(f"{name}: 预测形状 {pred.shape} != 真值 {m['P'].shape}")
        s = score(m["P"], pred)
        s["machine"] = i
        per_machine.append(s)
        all_et.append(M.e_theta(m["P"], pred))
        all_ep.append(M.e_t(m["P"], pred))
        all_ei.append(M.err_index(m["P"], pred))

    et, ep, ei = map(np.concatenate, (all_et, all_ep, all_ei))
    out = {
        "method": name,
        "source": source,
        "notes": notes,
        "protocol": PROTOCOL,
        "n_poses_total": int(len(et)),
        "pooled": {
            "e_theta_mean": float(et.mean()), "e_theta_p95": float(np.percentile(et, 95)),
            "e_t_mean": float(ep.mean()), "e_t_p95": float(np.percentile(ep, 95)),
            "err_index_mean": float(ei.mean()), "err_index_p95": float(np.percentile(ei, 95)),
        },
        "per_machine": per_machine,
    }
    return out
