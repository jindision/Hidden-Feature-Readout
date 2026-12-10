#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""21_user_frame/run.py — 主对比在使用方坐标下重跑。

协议：
  - 同一批 10 台机器、20 组参考、5,000 测试位姿（种子不变）；
  - 线性位姿域读出（本文 AG2、仿射）在使用方坐标下重新拟合；
  - SVR 残差回归在使用方坐标下重新拟合（同一超参网格与时间预算）；
  - 以 G 为初值的网络基线（迁移微调、偏差网络）在核心坐标训练，预测换算到使用方；
  - 所有误差在使用方坐标统计。

输出：results/main_user.json、results/perpose/*.npz
"""
import json
import sys
import time
import numpy as np
from pathlib import Path
from sklearn.svm import SVR

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "00_common"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import compensation as C      # noqa: E402
import direct_pipeline as DP  # noqa: E402
from core import frame as F   # noqa: E402
from core import metrics as M  # noqa: E402

GRID_C = (1.0, 10.0, 100.0, 1000.0)
GRID_EPS = (1e-3,)
GRID_GAMMA = (0.1, 0.5, 1.0, 2.0)
FOLDS = 5


def fit_svr_user(inp):
    half = DP.HALF_USER
    Xr, Xe = C.norm_input(inp["ref_lengths"]), C.norm_input(inp["L_test"])
    g_ref, g_test = C.g_predict(inp["ref_lengths"]), C.g_predict(inp["L_test"])
    Y = (F.to_user(inp["ref_poses"]) - F.to_user(g_ref)) / half
    t0 = time.perf_counter()
    deadline = t0 + C.BUDGET_TOTAL_S / C.N_MACHINES
    n = len(Xr)
    folds = [np.setdiff1d(np.arange(n), np.arange(f, n, FOLDS)) for f in range(FOLDS)]
    vals = [np.arange(f, n, FOLDS) for f in range(FOLDS)]
    best = None
    for c_ in GRID_C:
        for eps in GRID_EPS:
            for gamma in GRID_GAMMA:
                err = 0.0
                for tr, va in zip(folds, vals):
                    for j in range(6):
                        m = SVR(kernel="rbf", C=c_, epsilon=eps, gamma=gamma).fit(Xr[tr], Y[tr, j])
                        err += float(np.sum((m.predict(Xr[va]) - Y[va, j]) ** 2))
                if best is None or err < best[0]:
                    best = (err, c_, eps, gamma)
                if time.perf_counter() > deadline:
                    break
            if time.perf_counter() > deadline:
                break
        if time.perf_counter() > deadline:
            break
    _, c_, eps, gamma = best
    delta = np.column_stack([SVR(kernel="rbf", C=c_, epsilon=eps, gamma=gamma)
                            .fit(Xr, Y[:, j]).predict(Xe) for j in range(6)])
    return F.to_user(g_test) + delta * half


def stat(P, Q):
    return {"e_theta": float(M.e_theta(P, Q).mean()),
            "e_t": float(M.e_t(P, Q).mean()),
            "err": float(M.err_index(P, Q).mean())}


def main():
    inps = C.machine_inputs("A", n_ref=20)
    Ptrue = np.vstack([F.to_user(i["P_true"]) for i in inps])
    methods = {}

    # 1) G 无补偿
    Pg = np.vstack([F.to_user(C.g_predict(i["L_test"])) for i in inps])
    methods["g"] = (Pg, "G_user = T(G_core)")

    # 2) 本文 AG2：使用方坐标重拟合
    cfg = dict(DP.DEFAULT_CFG)
    cfg.update(dict(head="gmerge2", cv_lambda=True, penalize_intercept=False, steps=0, frame="user"))
    Q = []
    for inp in inps:
        pose, _, _, _ = DP.fit_predict(inp, cfg, head=DP.gmerge2_head())
        Q.append(pose)
    methods["ours"] = (np.vstack(Q), "AG2 refit in user frame")

    # 3) 仿射：使用方坐标重拟合
    cfg = dict(DP.DEFAULT_CFG)
    cfg.update(dict(head="affine", cv_lambda=True, penalize_intercept=False, steps=0, frame="user"))
    Q = []
    for inp in inps:
        pose, _, _, _ = DP.fit_predict(inp, cfg, head=DP.affine_head())
        Q.append(pose)
    methods["affine_user"] = (np.vstack(Q), "affine refit in user frame")

    # 4) SVR：使用方坐标重拟合
    Q = [fit_svr_user(inp) for inp in inps]
    methods["svr_user"] = (np.vstack(Q), "SVR refit in user frame")

    # 5) 以 G 为初值的网络基线：沿用核心坐标训练结果，预测换算
    D = HERE / "results" / "perpose"
    for name in ("tl_all", "tl_last", "dev"):
        z = np.load(D / f"{name}.npz")
        methods[name] = (z["P_pred"], "archived user-frame predictions")

    # 落盘
    out = {"protocol": "user frame; same machines/refs/poses; linear pose-domain regressors refit",
           "methods": {}}
    root = HERE / "results" / "perpose"
    root.mkdir(parents=True, exist_ok=True)
    for k, (Q, note) in methods.items():
        s = stat(Ptrue, Q)
        out["methods"][k] = {**s, "note": note}
        np.savez_compressed(root / f"{k}.npz", P_true=Ptrue, P_pred=Q)
        print("%-12s eθ %.6f  e_t %.4f  comp %.6f   (%s)" % (k, s["e_theta"], s["e_t"], s["err"], note))
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "main_user.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()