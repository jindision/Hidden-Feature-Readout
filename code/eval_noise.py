#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""参考测量噪声鲁棒性扫描（solve.py --noise 调用）。

输出：docs/results/noise/noise_sweep.csv / .json
"""
import csv
import itertools
from functools import lru_cache
import json
import sys
from pathlib import Path

import numpy as np

# ---- 路径自发现：找到含 core/ 的目录（04_算法）。合并搬移后无需改 import ----
# 本包自包含：core\ 就在本目录
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from core import geometry as G
from core import net as N
from core import metrics as M  # noqa: E402
from solve import UncertaintySolver, build_test_machines  # noqa: E402

SEED = 20261115
N_POSE = 5000          # 与主评估使用同样5000个留出测试位姿
N_REF = 20
LAM = 0.03
OUT_DIR = BASE / "docs" / "results" / "noise"


# =====================================================================
# 噪声注入、成对测量适配与扫描
# =====================================================================
def inject_noise(ref_poses, ref_lengths, sigma_pos_mm, sigma_ang_deg,
                 sigma_rod_mm, rng):
    """Independent per-channel Gaussian reference noise; never mutate inputs.

    Sigmas are experimental assumptions, not conversions of device error limits.
    """
    poses = np.asarray(ref_poses, dtype=float)
    lengths = np.asarray(ref_lengths, dtype=float)
    sigmas = np.array([sigma_ang_deg] * 3 + [sigma_pos_mm] * 3, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 6 or poses.shape != lengths.shape:
        raise ValueError("Reference poses and lengths must be paired [N,6]")
    if not (np.isfinite(poses).all() and np.isfinite(lengths).all()):
        raise ValueError("References must be finite")
    if not np.isfinite(sigmas).all() or np.any(sigmas < 0) or not np.isfinite(sigma_rod_mm) or sigma_rod_mm < 0:
        raise ValueError("Noise sigmas must be finite and non-negative")
    return (poses + rng.standard_normal(poses.shape) * sigmas,
            lengths + rng.standard_normal(lengths.shape) * sigma_rod_mm)


def adapt_from_measurements(model, ref_poses, ref_lengths, W, lam=LAM):
    # 显式保留 output_only 作对照基线，不随默认策略变化。
    from modules.adapt import adapt_from_measurements as adapt_pairs
    return adapt_pairs(model, ref_poses, ref_lengths, W=W, lam=lam, strategy="output_only")


@lru_cache(maxsize=1)
def _machines():
    # Geometry and clean test inputs are fixed for every noise level.
    return build_test_machines(N_POSE)


def run_noise_sweep(ref_sigmas_mm=(0.0, 0.02, 0.05, 0.1),
                    ref_sigmas_deg=(0.0, 0.005, 0.01),
                    rod_sigmas_mm=(0.0, 0.05, 0.1),
                    seed=SEED):
    """Full Cartesian sweep with paired sampling and common noise draws.

    Reference points and clean test poses match the published evaluation.
    ``seed`` controls reference-noise realizations only, allowing repeated
    noise experiments while retaining the same geometry and reference budget.
    Test lengths stay clean here, as required by this PR's reference-noise scope.
    """
    source = UncertaintySolver.load()
    rows = []
    for pos, ang, rod in itertools.product(ref_sigmas_mm, ref_sigmas_deg, rod_sigmas_mm):
        values = []
        baselines = []
        for i, m in enumerate(_machines()):
            idx = np.random.default_rng(SEED + 30000 + i).choice(REF_POOL_SIZE, N_REF, replace=False)
            ref = m["pool"][idx]
            lengths = G.forward_lengths(ref, m["geo"])
            ref_n, lengths_n = inject_noise(ref, lengths, pos, ang, rod,
                                            np.random.default_rng(seed + 40000 + i))
            model = source.residual.clone()
            adapt_from_measurements(model, ref_n, lengths_n, source.W)
            q0 = N.forward(m["L"], source.W)
            q = q0 + model.predict_delta(m["L"], q0)
            values.append(np.column_stack([M.e_theta(m["P"], q), M.e_t(m["P"], q), M.err_index(m["P"], q)]))
            baselines.append(M.err_index(m["P"], q0))
        v = np.vstack(values)
        base_mean = float(np.concatenate(baselines).mean())
        rows.append({"sigma_pos_mm": float(pos), "sigma_ang_deg": float(ang), "sigma_rod_mm": float(rod),
                     "err_index_mean": float(v[:, 2].mean()), "err_index_p95": float(np.percentile(v[:, 2], 95)),
                     "e_theta_mean": float(v[:, 0].mean()), "e_t_mean": float(v[:, 1].mean()),
                     "baseline_err_index_mean": base_mean,
                     "improvement_vs_nominal_pct": float((1 - v[:, 2].mean() / base_mean) * 100)})
    # Always compute degradation relative to zero noise, even for subset scans.
    zero = next((r["err_index_mean"] for r in rows if r["sigma_pos_mm"] == r["sigma_ang_deg"] == r["sigma_rod_mm"] == 0), None)
    if zero is None:
        zero = run_noise_sweep((0.,), (0.,), (0.,), seed)[0]["err_index_mean"]
    for row in rows:
        row["degradation_pct"] = (row["err_index_mean"] / zero - 1) * 100
    return rows


REF_POOL_SIZE = 800


# =====================================================================
# 写盘与入口（已写好，不需要改）
# =====================================================================
COLUMNS = ["sigma_pos_mm", "sigma_ang_deg", "sigma_rod_mm",
           "err_index_mean", "err_index_p95", "e_theta_mean", "e_t_mean",
           "degradation_pct", "baseline_err_index_mean", "improvement_vs_nominal_pct"]


def write_outputs(rows):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "noise_sweep.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    with open(OUT_DIR / "noise_sweep.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)


def main():
    print("=" * 62)
    print("参考噪声鲁棒性扫描")
    print("=" * 62)
    rows = run_noise_sweep()
    write_outputs(rows)

    print(f"\n{'位置σ':>8}{'角度σ':>10}{'杆长σ':>10}{'err_index':>13}{'降幅损失':>11}")
    for r in rows:
        print(f"{r['sigma_pos_mm']:>8.3f}{r['sigma_ang_deg']:>10.4f}"
              f"{r['sigma_rod_mm']:>10.3f}{r['err_index_mean']:>13.6f}"
              f"{r['degradation_pct']:>10.1f}%")
    print(f"\n已写入 {OUT_DIR / 'noise_sweep.csv'}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
