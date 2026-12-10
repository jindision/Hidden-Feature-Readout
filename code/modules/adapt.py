#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单机适配——历史编号 M3：用 20 组成对参考测量把网络校准到具体机构。

默认策略 last_hidden：冻结第一层；末隐层按 0.25 降尺度后用岭回归拟合输出层，
再对末隐层/输出层做 30 步带锚定的 Adam 微调。output_only 作为对照基线原样保留。
选参与验证记录见 docs/results/adapt_strategies_validation。
误差量是六输出坐标之差，不是 SE(3) 旋量。
"""
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core import geometry as G  # noqa: E402
from core import net as N  # noqa: E402


def reference_targets(geo, ref_poses, W=None):
    """参考集 -> (L, q0, dY)。ref_poses 必须是该机构的**真实**位姿。"""
    W = W if W is not None else _load_weights()
    ref_poses = np.atleast_2d(ref_poses)
    L = G.forward_lengths(ref_poses, geo)
    q0 = N.forward(L, W)
    return L, q0, ref_poses - q0


def adapt(model, geo, ref_poses, W=None, lam=0.03, return_model=True,
          strategy=None, ref_lengths=None):
    strategy = DEFAULT_STRATEGY if strategy is None else strategy
    lengths = G.forward_lengths(ref_poses, geo) if ref_lengths is None else ref_lengths
    adapt_from_measurements(model, ref_poses, lengths, W=W, lam=lam, strategy=strategy)
    return model if return_model else None


_WEIGHTS = None


def _load_weights():
    global _WEIGHTS
    if _WEIGHTS is None:
        _WEIGHTS = N.load_weights_txt(N.find_weights(_ROOT))
    return _WEIGHTS


# 策略配置：独立开发集锁定后经留出集验证（2026-11-21）。
STRATEGIES = ("output_only", "last_hidden", "weighted_ls", "low_rank")
DEFAULT_STRATEGY = "last_hidden"
STRATEGY_CONFIG = {"ridge_lambda": 0.03, "last_hidden_steps": 30,
                   "last_hidden_lr": 0.0005, "last_hidden_scale": 0.25, "low_rank": 3,
                   "weights_without_uncertainty": "equal; homoscedastic references"}


def _weighted_ridge(model, X, Y, weights, lam):
    H = model.mlp.features(X)
    H1 = np.column_stack((H, np.ones(len(H))))
    A = H1.T @ (weights[:, None] * H1) + lam * np.eye(H1.shape[1])
    sol = np.linalg.solve(A, H1.T @ (weights[:, None] * Y))
    model.mlp.W[-1], model.mlp.b[-1] = sol[:-1], sol[-1]


def _last_hidden(model, X, Y, lam):
    """Desaturate the last hidden layer, fit output, then fixed-step Adam.

    The scale/steps/lr are selected on independent development machines only.
    Same lambda, 20 measured pairs, normalization and initial model as baseline.
    Both W2/b2 and output W3/b3 are updated; W1/b1 stay frozen.
    """
    model.mlp.W[1] *= STRATEGY_CONFIG["last_hidden_scale"]
    model.mlp.b[1] *= STRATEGY_CONFIG["last_hidden_scale"]
    model.mlp.adapt_output_layer(X, Y, lam=lam)
    first = np.tanh(X @ model.mlp.W[0] + model.mlp.b[0])
    params = [model.mlp.W[1], model.mlp.b[1], model.mlp.W[2], model.mlp.b[2]]
    anchors = [p.copy() for p in params]
    moment = [np.zeros_like(p) for p in params]
    variance = [np.zeros_like(p) for p in params]
    for step in range(1, STRATEGY_CONFIG["last_hidden_steps"] + 1):
        W2, b2, W3, b3 = params
        h = np.tanh(first @ W2 + b2)
        delta = (h @ W3 + b3 - Y) * (2.0 / len(Y))
        back = (delta @ W3.T) * (1.0 - h*h)
        grads = [first.T @ back, back.sum(0), h.T @ delta, delta.sum(0)]
        for j, (p, g, anchor) in enumerate(zip(params, grads, anchors)):
            g = g + 2 * lam * (p - anchor)
            moment[j] = .9 * moment[j] + .1 * g
            variance[j] = .999 * variance[j] + .001 * g*g
            mh, vh = moment[j]/(1-.9**step), variance[j]/(1-.999**step)
            p -= STRATEGY_CONFIG["last_hidden_lr"] * mh / (np.sqrt(vh) + 1e-8)


def _low_rank(model, X, Y, lam):
    """Rank-3 reduced-rank ridge update to pretrained output weights."""
    H = model.mlp.features(X)
    hbar = H.mean(0)
    residual = Y - (H @ model.mlp.W[-1] + model.mlp.b[-1])
    ybar = residual.mean(0)
    Hc, Yc = H-hbar, residual-ybar
    A = Hc.T @ Hc + lam * np.eye(Hc.shape[1])
    C = Hc.T @ Yc
    chol = np.linalg.cholesky(A)
    U, singular, Vt = np.linalg.svd(np.linalg.solve(chol, C), full_matrices=False)
    rank = STRATEGY_CONFIG["low_rank"]
    truncated = (U[:, :rank] * singular[:rank]) @ Vt[:rank]
    update = np.linalg.solve(chol.T, truncated)
    model.mlp.W[-1] = model.mlp.W[-1] + update
    model.mlp.b[-1] = model.mlp.b[-1] + ybar - hbar @ update


def adapt_from_measurements(model, ref_poses, ref_lengths, W=None, lam=0.03,
                            strategy=DEFAULT_STRATEGY, ref_weights=None):
    """Paired measured poses and lengths, already aligned to the v2 convention.

    Residuals are coordinate differences in degrees/mm, not SE(3) twists.
    ref_weights are positive relative inverse-variance weights. Without
    instrument uncertainty weighted_ls uses equal weights; no test-based
    uncertainty is invented. This is an explicit homoscedastic control.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; choose {STRATEGIES}")
    poses, lengths = np.asarray(ref_poses, dtype=float), np.asarray(ref_lengths, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 6 or poses.shape != lengths.shape or len(poses) < 1:
        raise ValueError("Paired reference poses and lengths must be nonempty [N,6]")
    if not (np.isfinite(poses).all() and np.isfinite(lengths).all()) or not np.isfinite(lam) or lam <= 0:
        raise ValueError("Finite references and positive finite lambda are required")
    W = W if W is not None else _load_weights()
    q0 = N.forward(lengths, W)
    targets = poses-q0
    X = model._nx(model.features(lengths, q0))
    Y = (targets-model.ym)/model.ys
    if strategy == "output_only":
        model.adapt(lengths, q0, targets, lam=lam)
    elif strategy == "weighted_ls":
        weights = np.ones(len(poses)) if ref_weights is None else np.asarray(ref_weights, dtype=float)
        if weights.shape != (len(poses),) or not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("ref_weights must be N finite positive values")
        _weighted_ridge(model, X, Y, weights/weights.mean(), lam)
    elif strategy == "last_hidden":
        _last_hidden(model, X, Y, lam)
    else:
        _low_rank(model, X, Y, lam)
    if not all(np.isfinite(p).all() for p in model.mlp.W+model.mlp.b):
        raise RuntimeError("Adaptation produced nonfinite weights")
    return model


def adapt_v2(model, geo, ref_poses, W=None, strategy=DEFAULT_STRATEGY, lam=0.03):
    return adapt_from_measurements(model, ref_poses, G.forward_lengths(ref_poses, geo),
                                   W=W, lam=lam, strategy=strategy)
