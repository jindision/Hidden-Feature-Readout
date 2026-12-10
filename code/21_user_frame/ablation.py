#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""21_user_frame/ablation.py — 消融表在使用方坐标下重跑。"""
import json
import sys
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "00_common"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import compensation as C      # noqa: E402
import direct_pipeline as DP  # noqa: E402
from core import frame as F   # noqa: E402
from core import metrics as M  # noqa: E402

inps = C.machine_inputs("A", n_ref=20)
Ptrue = np.vstack([F.to_user(i["P_true"]) for i in inps])


def score(Q):
    return float(M.err_index(Ptrue, Q).mean())


def run(head, **kw):
    cfg = dict(DP.DEFAULT_CFG)
    cfg.update(dict(head=head, steps=0, frame="user"))
    cfg.update(kw)
    Q = [DP.fit_predict(inp, cfg, head=DP.HEADS[head]())[0] for inp in inps]
    return score(np.vstack(Q))


def hidden_only():
    """去掉 G 的输出块，只用 [a4, 15 个乘积] 拟合使用方残差。"""
    head = DP.gmerge2_head()
    Q = []
    for inp in inps:
        g_ref = C.g_predict(inp["ref_lengths"])
        H = DP.features(head, inp["ref_lengths"], g_ref, frame="user")[:, 6:]
        Z = (F.to_user(inp["ref_poses"]) - F.to_user(g_ref)) / DP.HALF_USER
        lam, _ = DP.select_lambda(H, Z, penalize_intercept=False)
        w, b0 = DP.ridge_fit(H, Z, lam, penalize_intercept=False)
        g_test = C.g_predict(inp["L_test"])
        Ht = DP.features(head, inp["L_test"], g_test, frame="user")[:, 6:]
        Q.append(F.to_user(g_test) + (Ht @ w + b0) * DP.HALF_USER)
    return score(np.vstack(Q))


rows = {}
rows["full"] = run("gmerge2", cv_lambda=True, penalize_intercept=False)
rows["no_products"] = run("gmerge", cv_lambda=True, penalize_intercept=False)
rows["no_block"] = run("gmerge2", cv_lambda=True, penalize_intercept=False, block_penalties=False)
rows["no_hidden"] = run("affine", cv_lambda=True, penalize_intercept=False)
rows["no_output"] = hidden_only()
rows["gradient"] = run("dev", steps=30, descale=1.0)
rows["fixed_lambda"] = run("gmerge2", cv_lambda=False, penalize_intercept=False,
                           lam=1e-2, lam_hidden=1e-2)
for k, v in rows.items():
    print("%-14s %.6f  (%+.1f%%)" % (k, v, 100 * (v / rows["full"] - 1)))

(HERE / "results").mkdir(exist_ok=True)
(HERE / "results" / "ablation_user.json").write_text(
    json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")