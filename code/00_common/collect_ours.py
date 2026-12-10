#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""collect_ours.py — 把本方案在 04_算法 里已经算好的结果复制进 07_ours/results/。

不重算，只读 04_算法/docs 下的结果文件，加上 source 字段，保证论文里每个数字都能追溯到来源。
同时现算名义网络裸推（B0）作为无补偿基线。
运行（在 对比实验/ 下）：python 00_common/collect_ours.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol as P  # noqa: E402

ALGO = P.ALGO
RES = HERE.parent / "07_ours" / "results"
RES.mkdir(parents=True, exist_ok=True)

def write(name, d):
    (RES / name).write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", name)

# ---- 名义网络裸推（B0，无补偿） ----
from solve import UncertaintySolver  # noqa: E402

nominal = UncertaintySolver()

def predict_nominal(L, _i=None):
    return nominal.predict(L)

r = P.evaluate("nominal_net", predict_nominal,
               source="04_算法/solve.py UncertaintySolver()（无残差网）",
               notes="名义网络 6-32-64-64-32-6 裸推，无补偿、无适配")
# 名义考卷：名义网络在它自己的训练结构上有多准（与各基线的 nominal_fit 同一套题）
fit = P.nominal_fit(lambda Ln: nominal.predict(Ln * (P.L_MAX - P.L_MIN) + P.L_MIN))
write("nominal_net.json", {"method": "nominal_net", "source": r["source"], "notes": r["notes"],
                           "protocol": P.PROTOCOL, "n_poses_total": r["n_poses_total"],
                           "pooled": r["pooled"], "nominal_fit": fit, "per_machine": r["per_machine"],
                           # 名义网络自己的训练量，供论文如实交代基线与它的预算差（数值读自该次训练的日志）
                           "training": {
                               "optimizer": "Adam + cosine decay", "device": "GPU",
                               "data": "名义几何，按批现生成（单/双/六自由度位姿混合，每轮 25,800 个）",
                               "steps": 5582950, "wall_seconds": 21600.6, "steps_per_second": 258,
                               "source": "5-2/训练/results/20261111_0634_基准/train.log（训练结束一行）"}})
print(f"  nominal_net: e_theta={r['pooled']['e_theta_mean']:.4f} e_t={r['pooled']['e_t_mean']:.3f} "
      f"err_index={r['pooled']['err_index_mean']:.4f}  |  名义拟合 err_index={fit['err_index_mean']:.5f}")

# ---- 本方案 NN 线（last_hidden，20 点） ----
ev = json.loads((ALGO / "docs" / "eval_result.json").read_text(encoding="utf-8"))
sol, base = ev["solution"], ev["baseline"]
write("ours_nn.json", {
    "method": "ours_nn",
    "source": "04_算法/docs/eval_result.json（solve.py --eval，默认 last_hidden）",
    "notes": "名义网 + 残差补偿网（12-32-32-6，公差预训练）+ 20 点单机适配（last_hidden）",
    "protocol": P.PROTOCOL,
    "config": ev.get("config"),
    "pooled": {
        "e_theta_mean": sol["e_theta"], "e_theta_p95": None,
        "e_t_mean": sol["e_t"], "e_t_p95": None,
        "err_index_mean": sol["err_index"], "err_index_p95": sol["err_index_p95"],
    },
    "baseline_in_that_run": base,
    "improvement_pct": ev["improvement"],
})
print(f"  ours_nn: e_theta={sol['e_theta']:.4f} e_t={sol['e_t']:.3f} err_index={sol['err_index']:.4f}")

# ---- 本方案 几何标定（20 点） ----
cmp_ = json.loads((ALGO / "docs" / "results" / "comparison" / "公平验证与重复实验.json").read_text(encoding="utf-8"))
rows = cmp_["summaries"]                      # 12 行：6 场景 × {calib, nn}
by_scn = {}
for r in rows:
    by_scn.setdefault(r["scenario"], {})[r["method"]] = r
calib_clean = by_scn["clean"]["calib"]
calib_worst = by_scn["max_reference_noise"]["calib"]

def _arm(r):
    return {"err_index_mean": r["repeat_mean"], "err_index_std": r["repeat_std"],
            "err_index_p95": r["p95_mean_across_repeats"],
            "e_theta_mean": r["e_theta_mean"], "e_t_mean": r["e_t_mean"],
            "failed_solves_total": r["failed_solves_total"]}

write("ours_calibration.json", {
    "method": "ours_calibration",
    "source": "04_算法/docs/results/comparison/公平验证与重复实验.json（验证与对照.py，6 场景 × 5 重复）",
    "notes": "几何标定（8 维可辨识参数，最小二乘）+ Newton 解算，20 个成对参考点",
    "protocol": P.PROTOCOL,
    "pooled": _arm(calib_clean),              # 主表数字 = clean 场景
    "by_noise_scenario": {k: {"calibration": _arm(v["calib"]), "nn_output_only": _arm(v["nn_paired"])}
                          for k, v in by_scn.items()},
})
print(f"  ours_calibration (clean): err_index={calib_clean['repeat_mean']:.3e}  "
      f"(worst noise: {calib_worst['repeat_mean']:.4f})")
