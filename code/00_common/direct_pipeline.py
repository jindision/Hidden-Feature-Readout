#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""direct_pipeline.py — 00_common — 可换模块的直接修正管线（第二轮消融用，只增不改）。

直接修正类方法的共同骨架只有四块，这块文件把每一块做成可替换的：
  输入表示    ours  [L, q0] 物理量，用预训练残差网的训练集标准化常数
              dev   [归一化杆长, G 的归一化输出]（位姿偏差网络的做法）
  补偿头      ours  12-32-32-6（04_算法 的预训练残差网，1,670 参数）
              dev   12-32-64-64-32-6（隐层取 G 的权重、新增 6 行输入权重置零、输出层置零）
              affine 线性仿射 7→6（位姿误差最小二乘修正的头，42 系数）
  岭回归      截距罚不罚、λ 固定还是 5 折交叉验证选、参考对等权还是 Huber 重加权
  可选微调    闭式解之后再做若干步全批量 Adam（带 L2 锚），或不做

G 始终冻结；预测一律是 G(L) + 解码(网络输出)，所以“0 步微调”就等于 G。
本文件只读 04_算法 的随包模型与 00_common/compensation.py 的公共件，不改任何既有文件。
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compensation as C  # noqa: E402
from core import net as N  # noqa: E402  （04_算法/core/net.py，由 compensation 加入 sys.path）
from core import frame as F  # noqa: E402

HALF = np.asarray(C.nominal_weights()["opt_span"], dtype=float) / 2.0    # 六个输出量各自的半幅
# 使用方坐标下的半幅：把核心位姿盒的像采样后取范围（同一物理工作空间）
_RNG_UI = np.random.default_rng(20261130)
_PB = _RNG_UI.uniform(C.G.OPT_BOUND[1], C.G.OPT_BOUND[0], size=(200000, 6))
_UB = F.to_user(_PB)
HALF_USER = (_UB.max(axis=0) - _UB.min(axis=0)) / 2.0
LAMBDAS = (1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2)      # 与位姿误差最小二乘修正同一套候选
FOLDS = 5


# =====================================================================
# 头
# =====================================================================
def ours_head():
    """本文的预训练残差网（04_算法 随包模型）。"""
    m = C.ours_residual_state().residual
    return {"kind": "ours",
            "W": [w.copy() for w in m.mlp.W], "b": [bb.copy() for bb in m.mlp.b],
            "xm": m.xm.copy(), "xs": m.xs.copy(), "ym": m.ym.copy(), "ys": m.ys.copy()}


def dev_head():
    """位姿偏差网络的头：隐层取 G 的权重（首层加 6 行零），输出层置零，所以 0 步时输出恰为 G。"""
    Ws, bs = C.g_layers()
    W = [w.copy() for w in Ws]
    b = [bb.copy() for bb in bs]
    W[0] = np.vstack([W[0], np.zeros_like(W[0])])
    W[-1][...] = 0.0
    b[-1][...] = 0.0
    return {"kind": "dev", "W": W, "b": b}


def affine_head():
    """线性仿射头：没有网络权重，特征是 [G(L)/half, 1]，输出是归一化位姿误差。"""
    return {"kind": "affine", "W": [], "b": []}


def quad_head():
    """二次特征头：在仿射基上补平方项与交叉项（6 -> 27 维），仍是闭式岭回归。
    用来判断位姿误差最小二乘修正的 0.0248 里有多少是“只能用线性”造成的。"""
    return {"kind": "quad", "W": [], "b": []}


def merge_head():
    """融合头：G 的输出 + 本文预训练残差网的末隐层特征（32 维），一起进闭式岭回归。
    位姿误差最小二乘修正的“线性读出 + 交叉验证选 λ”装在本文的预训练特征上，
    输出层由 32→6 换成 (6+32)→6，参数量 234。"""
    h = ours_head()
    h["kind"] = "merge"
    return h


def gmerge_head():
    """融合头（另一版）：G 的输出 + G 自己的末隐层特征（位姿偏差网络的隐层），闭式岭回归读出。
    这一版只用 G 的权重，不需要本文残差网的预训练。"""
    h = dev_head()
    h["kind"] = "gmerge"
    return h


def gmerge2_head():
    """在 gmerge 上加两个模块（第二轮消融）：
    1) a4 前 6 个分量的成对乘积（15 维）作为附加特征；
    2) 双块岭回归：输出块与隐层/乘积块分开罚，λ 比值由 5 折 CV 在 6×3 网格上选。
    仍为闭式解，无梯度步。"""
    h = gmerge_head()
    h["kind"] = "gmerge2"
    return h


def clone_head(head):
    return {k: ([x.copy() for x in v] if isinstance(v, list) else (v.copy() if isinstance(v, np.ndarray) else v))
            for k, v in head.items()}


def n_parameters(head):
    if head["kind"] == "affine":
        return 7 * 6
    if head["kind"] == "quad":
        return 28 * 6
    if head["kind"] == "merge":
        return 38 * 6
    if head["kind"] == "gmerge":
        return 38 * 6
    if head["kind"] == "gmerge2":
        return (38 + 15) * 6
    return int(sum(w.size for w in head["W"]) + sum(bb.size for bb in head["b"]))


# =====================================================================
# 特征与编码
# =====================================================================
def features(head, L, q0, frame="core"):
    user = (frame == "user")
    if head["kind"] == "ours":
        X = np.hstack([np.atleast_2d(L), np.atleast_2d(q0)])
        return (X - head["xm"]) / head["xs"]
    if head["kind"] == "dev":
        return np.hstack([C.norm_input(L), C.to_norm_target(q0)])
    if head["kind"] == "quad":
        u = (F.to_user(q0) if user else np.atleast_2d(q0)) / (HALF_USER if user else HALF)
        cols = [u] + [u[:, i:i + 1] ** 2 for i in range(6)] + \
               [u[:, i:i + 1] * u[:, j:j + 1] for i in range(6) for j in range(i + 1, 6)]
        return np.hstack(cols)
    if head["kind"] == "merge":
        Xo = (np.hstack([np.atleast_2d(L), np.atleast_2d(q0)]) - head["xm"]) / head["xs"]
        q = (F.to_user(q0) if user else np.atleast_2d(q0)) / (HALF_USER if user else HALF)
        return np.hstack([q, last_hidden(head, Xo)])
    if head["kind"] in ("gmerge", "gmerge2"):
        Xd = np.hstack([C.norm_input(L), C.to_norm_target(q0)])
        a4 = last_hidden(head, Xd)
        q = (F.to_user(q0) if user else np.atleast_2d(q0)) / (HALF_USER if user else HALF)
        base = np.hstack([q, a4])
        if head["kind"] == "gmerge":
            return base
        a = base[:, 6:12]
        prods = [a[:, i:i + 1] * a[:, j:j + 1] for i in range(6) for j in range(i + 1, 6)]
        return np.hstack([base] + prods)
    q = (F.to_user(q0) if user else np.atleast_2d(q0)) / (HALF_USER if user else HALF)
    return q                                   # affine：截距列由岭回归自己加


def encode(head, delta, frame="core"):
    """物理残差 -> 网络输出的归一化空间。"""
    if head["kind"] == "ours":
        return (np.atleast_2d(delta) - head["ym"]) / head["ys"]
    half = HALF_USER if frame == "user" else HALF
    return np.atleast_2d(delta) / half


def decode(head, z, frame="core"):
    if head["kind"] == "ours":
        return z * head["ys"] + head["ym"]
    half = HALF_USER if frame == "user" else HALF
    return z * half


def forward(head, X):
    a = X
    for i, (W, b) in enumerate(zip(head["W"], head["b"])):
        a = a @ W + b
        if i < len(head["W"]) - 1:
            a = np.tanh(a)
    return a


def last_hidden(head, X):
    a = X
    for W, b in zip(head["W"][:-1], head["b"][:-1]):
        a = np.tanh(a @ W + b)
    return a


# =====================================================================
# 岭回归（截距罚不罚可换）与交叉验证选 λ
# =====================================================================
def ridge_fit(H, Z, lam, penalize_intercept=True, weights=None):
    """输出层的闭式岭回归。penalize_intercept=False 时截距不受罚（位姿误差最小二乘修正的做法）。
    weights 给定时按行加权（Huber 重加权用）。"""
    H1 = np.hstack([H, np.ones((len(H), 1))])
    if weights is None:
        A = H1.T @ H1
        rhs = H1.T @ Z
    else:
        w = np.asarray(weights, dtype=float)
        w = w / w.mean()
        A = H1.T @ (w[:, None] * H1)
        rhs = H1.T @ (w[:, None] * Z)
    pen = lam * np.eye(H1.shape[1])
    if not penalize_intercept:
        pen[-1, -1] = 0.0
    sol = np.linalg.solve(A + pen + 1e-12 * np.eye(H1.shape[1]), rhs)
    return sol[:-1], sol[-1]


def select_lambda(H, Z, lambdas=LAMBDAS, folds=FOLDS, penalize_intercept=False):
    """参考测量上的 5 折交叉验证选岭系数；并列时取小 λ（与 13 号方法一致）。

    每折的 ΦᵀΦ 与 ΦᵀZ 只算一次（原来每个 λ 重算一遍），算术与 ridge_fit 逐位一致。"""
    n = len(H)
    H1 = np.hstack([H, np.ones((n, 1))])
    eye = np.eye(H1.shape[1])
    prepared = []
    for f in range(folds):
        va = np.arange(f, n, folds)
        tr = np.setdiff1d(np.arange(n), va)
        prepared.append((va, H1[tr].T @ H1[tr], H1[tr].T @ Z[tr]))
    best = None
    for lam in lambdas:
        pen = lam * eye
        if not penalize_intercept:
            pen = pen.copy()
            pen[-1, -1] = 0.0
        err = 0.0
        for va, A, rhs in prepared:
            sol = np.linalg.solve(A + pen + 1e-12 * eye, rhs)
            err += float(np.sum((H[va] @ sol[:-1] + sol[-1] - Z[va]) ** 2))
        if best is None or err < best[0]:
            best = (err, lam)
    return best[1], best[0]


def huber_weights(resid, k=1.345, rounds=4):
    """按残差范数给参考对加权（14 号方法的 Huber 做法，1.4826·MAD 尺度）。"""
    rn = np.linalg.norm(np.atleast_2d(resid), axis=1)
    s = 1.4826 * float(np.median(np.abs(rn - np.median(rn))))
    if s <= 1e-12:
        return np.ones(len(rn))
    return np.minimum(1.0, k * s / np.maximum(rn, 1e-12))


# =====================================================================
# 可选微调：全批量 Adam + L2 锚（本文原来的做法，层数与步数可变）
# =====================================================================
def adam_finetune(head, X, Z, steps, lr, layers, anchor_lambda=0.03):
    """layers 是要更新的层号（0 起）。锚到微调前的参数，梯度里加 2·λ·(p−anchor)。"""
    acts = [X]
    a = X
    for i, (W, b) in enumerate(zip(head["W"], head["b"])):
        a = a @ W + b
        if i < len(head["W"]) - 1:
            a = np.tanh(a)
            acts.append(a)
    params = [(i, "W") for i in layers] + [(i, "b") for i in layers]
    anchors = {k: head[k[1]][k[0]].copy() for k in params}
    moment = {k: np.zeros_like(anchors[k]) for k in params}
    variance = {k: np.zeros_like(anchors[k]) for k in params}
    n = len(X)
    for step in range(1, steps + 1):
        # 前向
        h = [X]
        for i, (W, b) in enumerate(zip(head["W"], head["b"])):
            z = h[-1] @ W + b
            h.append(np.tanh(z) if i < len(head["W"]) - 1 else z)
        g = (h[-1] - Z) * (2.0 / n)
        for i in range(len(head["W"]) - 1, -1, -1):
            gW = h[i].T @ g
            gb = g.sum(0)
            if i in layers:
                for kind, gr in (("W", gW), ("b", gb)):
                    key = (i, kind)
                    gr = gr + 2 * anchor_lambda * (head[kind][i] - anchors[key])
                    moment[key] = .9 * moment[key] + .1 * gr
                    variance[key] = .999 * variance[key] + .001 * gr * gr
                    mh = moment[key] / (1 - .9 ** step)
                    vh = variance[key] / (1 - .999 ** step)
                    head[kind][i] -= lr * mh / (np.sqrt(vh) + 1e-8)
            if i > 0:
                g = (g @ head["W"][i].T) * (1.0 - h[i] ** 2)
    return head


# =====================================================================
# 一步到位：给定配置，适配一台机器并预测
# =====================================================================
DEFAULT_CFG = dict(head="ours", lam=0.03, cv_lambda=False, penalize_intercept=True,
                   descale=0.25, steps=30, lr=5e-4, layers=None, huber=False,
                   frame="core", block_penalties=True)


HEADS = {"ours": ours_head, "dev": dev_head, "affine": affine_head, "quad": quad_head,
         "merge": merge_head, "gmerge": gmerge_head, "gmerge2": gmerge2_head}
LINEAR_HEADS = ("affine", "quad", "merge", "gmerge", "gmerge2")      # 这几类的读出都是闭式岭回归，没有梯度微调

RATIOS = (1.0, 10.0, 100.0)


def _block_penalty(cols, lam_out, lam_hid):
    """输出块（前 6 列）与其余块（隐层+乘积）分别罚，截距不罚。"""
    d = np.zeros(cols)
    d[:6] = lam_out
    d[6:cols - 1] = lam_hid
    return np.diag(d)


def ridge_fit_blocks(H, Z, lam_out, lam_hid):
    H1 = np.hstack([H, np.ones((len(H), 1))])
    sol = np.linalg.solve(H1.T @ H1 + _block_penalty(H1.shape[1], lam_out, lam_hid)
                          + 1e-12 * np.eye(H1.shape[1]), H1.T @ Z)
    return sol[:-1], sol[-1]


def select_lambda_blocks(H, Z, lambdas=LAMBDAS, ratios=RATIOS, folds=FOLDS):
    """双块岭的 6×3 网格（λ_hid = ratio·λ_out）5 折 CV。"""
    n, cols = H.shape
    H1 = np.hstack([H, np.ones((n, 1))])
    eye = np.eye(cols + 1)
    prep = []
    for f in range(folds):
        va = np.arange(f, n, folds)
        tr = np.setdiff1d(np.arange(n), va)
        prep.append((va, H1[tr].T @ H1[tr], H1[tr].T @ Z[tr]))
    best = None
    for lo in lambdas:
        for r in ratios:
            D = _block_penalty(cols + 1, lo, lo * r)
            err = 0.0
            for va, A, rhs in prep:
                sol = np.linalg.solve(A + D + 1e-12 * eye, rhs)
                err += float(np.sum((H[va] @ sol[:-1] + sol[-1] - Z[va]) ** 2))
            if best is None or err < best[0]:
                best = (err, lo, lo * r)
    return best[1], best[2], best[0]


def fit_predict(inp, cfg=None, head=None):
    """返回 (测试位姿, fit_seconds, predict_seconds, 选择记录)。G 冻结，输出恒为 G(L)+解码(读出)。

    cfg['frame']='user' 时：
      - 线性读出（affine/quad/merge/gmerge/gmerge2）在**使用方坐标**下重新拟合；
      - 其他头（ours/dev）以核心坐标训练，最后把输出换算到使用方坐标。
    """
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    head = clone_head(head if head is not None else HEADS[cfg["head"]]())
    frame = cfg.get("frame", "core")
    linear_head = head["kind"] in LINEAR_HEADS
    use_user = (frame == "user" and linear_head)
    fenc = "user" if use_user else "core"
    import time
    t0 = time.perf_counter()

    g_ref = C.g_predict(inp["ref_lengths"])
    g_ref_f = F.to_user(g_ref) if use_user else g_ref
    X = features(head, inp["ref_lengths"], g_ref, frame=fenc)
    target = F.to_user(inp["ref_poses"]) if use_user else inp["ref_poses"]
    Z = encode(head, target - g_ref_f, frame=fenc)

    pick = {}
    if head["kind"] == "ours" and cfg["descale"] != 1.0:
        head["W"][1] = head["W"][1] * cfg["descale"]
        head["b"][1] = head["b"][1] * cfg["descale"]

    H = X if linear_head else last_hidden(head, X)
    lam = cfg["lam"]
    lam_hid = None
    block = bool(cfg.get("block_penalties", True))
    if head["kind"] == "gmerge2" and block:
        if cfg["cv_lambda"]:
            lam, lam_hid, cv_err = select_lambda_blocks(H, Z)
            pick["cv_mse"] = cv_err
        else:
            lam = float(cfg["lam"])
            lam_hid = float(cfg.get("lam_hidden", lam))
        pick["lambda_hidden"] = lam_hid
    elif cfg["cv_lambda"]:
        lam, cv_err = select_lambda(H, Z, penalize_intercept=cfg["penalize_intercept"])
        pick["cv_mse"] = cv_err
    weights = None
    if head["kind"] == "gmerge2" and block:
        w, b0 = ridge_fit_blocks(H, Z, lam, lam_hid)
    else:
        if cfg["huber"]:
            for _ in range(4):                                  # 4 轮重加权，首轮等权
                w, b0 = ridge_fit(H, Z, lam, cfg["penalize_intercept"],
                                  None if weights is None else weights)
                resid = Z - (H @ w + b0)
                weights = huber_weights(resid)
            pick["huber_rounds"] = 4
        w, b0 = ridge_fit(H, Z, lam, cfg["penalize_intercept"], weights)
    if linear_head:
        head["lin_w"] = np.vstack([w, b0[None, :]])
    else:
        head["W"][-1], head["b"][-1] = w, b0

    if cfg["steps"] and not linear_head:
        layers = cfg["layers"] if cfg["layers"] is not None else \
            ([1, 2] if head["kind"] == "ours" else list(range(len(head["W"]))))
        head = adam_finetune(head, X, Z, cfg["steps"], cfg["lr"], layers)
    fit_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    g_test = C.g_predict(inp["L_test"])
    g_test_f = F.to_user(g_test) if use_user else g_test
    Xte = features(head, inp["L_test"], g_test, frame=fenc)
    if linear_head:
        z = np.hstack([Xte, np.ones((len(Xte), 1))]) @ head["lin_w"]
    else:
        z = forward(head, Xte)
    pose = g_test_f + decode(head, z, frame=fenc)
    if frame == "user" and not use_user:
        pose = F.to_user(pose)
    pred_s = time.perf_counter() - t0

    pick.update({"lambda": float(lam), "penalize_intercept": bool(cfg["penalize_intercept"]),
                 "steps": int(cfg["steps"]), "params": n_parameters(head)})
    return pose, fit_s, pred_s, pick


def make_fit_predict(cfg):
    """给 run_suite / 阶梯脚本用的单机接口（每次从同一个初始头 clone）。"""
    base = HEADS[cfg["head"]]()

    def _fp(inp):
        pose, fit_s, pred_s, pick = fit_predict(inp, cfg, head=base)
        return {"pose": pose, "fit_seconds": fit_s, "predict_seconds": pred_s, "extra": pick}
    return _fp
