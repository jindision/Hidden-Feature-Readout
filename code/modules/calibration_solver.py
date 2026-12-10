#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""几何标定 + 物理解算（calibration solver，主推路径）。

运行：python solve.py --calib（或 python calibration_solver.py）
输出：docs/results/calibration/calib_eval.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# ---- 路径锚定：本文件在 modules\ 下，包根（含 core\）是上一级 ----
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from core import geometry as G  # noqa: E402
from core import metrics as M  # noqa: E402

SEED = 20261115
N_MACH = 10
N_POSE = 5000
REF_POOL = 800
N_REF = 20
OUT_DIR = BASE / "docs" / "results" / "calibration"


class CalibratedGeometrySolver:
    """几何标定 + 物理解算的解算器。"""

    def __init__(self, params_nominal, ref_poses, ref_lengths):
        self.params0 = dict(params_nominal)
        self.params = dict(params_nominal)
        self.calibrated_keys = []
        self.calib_seconds = 0.0
        t0 = time.time()
        self._calibrate(ref_poses, ref_lengths)
        self.calib_seconds = time.time() - t0

    def _calibrate(self, ref_poses, ref_lengths):
        """Identify eight effective geometry coordinates from paired references.

        Upper_Radis, Lower2bt and H_iron stay fixed. Their vertical effects
        are absorbed by Upper2gd and Upper2ht. This removes exact redundancy;
        individual physical heights are NOT separately recovered.
        """
        from scipy.optimize import least_squares
        ref_poses = np.asarray(ref_poses, dtype=float)
        ref_lengths = np.asarray(ref_lengths, dtype=float)
        if ref_poses.ndim != 2 or ref_poses.shape[1] != 6 or ref_lengths.shape != ref_poses.shape:
            raise ValueError("Paired reference poses and lengths must have shape [N,6]")
        if len(ref_poses) < 6 or not (np.isfinite(ref_poses).all() and np.isfinite(ref_lengths).all()):
            raise ValueError("Need at least six finite paired references")
        self.calibrated_keys = ["R", "r", "D", "d", "Upper2gd", "Upper2ht", "Cen_X", "Cen_Y"]
        initial = np.array([self.params0[k] for k in self.calibrated_keys])
        scales = np.maximum(np.abs(initial) * 0.01, 1.0)

        def params_at(x):
            params = dict(self.params0)
            params.update(zip(self.calibrated_keys, initial + x * scales))
            return params

        def residual(x):
            return (G.forward_lengths(ref_poses, G.build_geometry(params_at(x))) - ref_lengths).ravel()

        fit = least_squares(residual, np.zeros(len(initial)), bounds=(-10., 10.),
                            jac="3-point", ftol=1e-12, xtol=1e-12, gtol=1e-11, max_nfev=150)
        singular = np.linalg.svd(fit.jac, compute_uv=False)
        self.calibration_rank = int(np.sum(singular > singular[0] * 1e-8))
        self.calibration_condition = float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf
        self.calibration_rms_mm = float(np.sqrt(np.mean(fit.fun ** 2)))
        self.calibration_success = bool(fit.success)
        self.calibration_nfev = int(fit.nfev)
        if not fit.success or self.calibration_rank < len(initial):
            raise RuntimeError("Geometry calibration failed or reference set is rank deficient")
        self.params = params_at(fit.x)
        self.geo = G.build_geometry(self.params)

    def _length_jacobian(self, pose, lengths):
        """六杆长对 [RX, RY, RZ, X, Y, Z] 的导数，按 v2 机体系平移、角度制。"""
        angles = pose[:, :3] * [1., 1., -1.]  # v2: Rx(RX) Ry(RY) Rz(-RZ)
        rotation = Rotation.from_euler("XYZ", angles, degrees=True).as_matrix()
        center = pose[:, 3:] + [self.geo["cx"], self.geo["cy"], self.geo["z_off"]]
        upper = center[:, None, :] + self.geo["r_Mat"]
        rod = upper - self.geo["Base_pos"] @ rotation  # 两端都在动平台坐标系
        direction = rod / np.where(lengths > 0, lengths, 1.)[:, :, None]
        moment = np.cross(upper, direction)
        # 角导数为 (upper × direction) 在三个瞬时转轴上的投影。
        rz = np.deg2rad(pose[:, 2:3])
        d_rx = np.einsum("nij,nj->ni", moment, rotation[:, 0, :])
        d_ry = -moment[:, :, 0] * np.sin(rz) + moment[:, :, 1] * np.cos(rz)
        angular = np.deg2rad(np.stack((d_rx, d_ry, -moment[:, :, 2]), axis=2))
        return np.concatenate((angular, direction), axis=2)

    def predict(self, L):
        """Batch Newton solve on calibrated geometry, zero pose initialization.

        No true geometry or test poses are available here. Batch timing is
        throughput timing, not a measurement of single-sample deployment latency.
        """
        L = np.atleast_2d(np.asarray(L, dtype=float))
        if L.ndim != 2 or L.shape[1] != 6 or not np.isfinite(L).all():
            raise ValueError("Lengths must be finite [N,6]")
        pose = np.zeros_like(L)
        if len(L) == 0:
            self.last_failures = 0
            self.last_residual_mm = np.empty(0)
            self.last_iterations = 0
            return pose
        max_iter, tol = 25, 1e-8
        lengths = np.broadcast_to(G.forward_lengths(pose[:1], self.geo), L.shape).copy()
        for iteration in range(max_iter):
            residual = lengths - L
            active = np.linalg.norm(residual, axis=1) > tol
            if not active.any():
                break
            rows = np.flatnonzero(active)
            x, r, target = pose[rows], residual[rows], L[rows]
            J = self._length_jacobian(x, lengths[rows])
            try:
                delta = np.linalg.solve(J, -r[..., None])[..., 0]
            except np.linalg.LinAlgError:
                delta = np.array([np.linalg.lstsq(j, -v, rcond=1e-10)[0] for j, v in zip(J, r)])
            old_cost = np.sum(r * r, axis=1)
            trial = x + delta
            trial_lengths = G.forward_lengths(trial, self.geo)
            new_cost = np.sum((trial_lengths - target) ** 2, axis=1)
            for _ in range(10):
                worse = new_cost > old_cost
                if not worse.any():
                    break
                delta[worse] *= 0.5
                trial[worse] = x[worse] + delta[worse]
                trial_lengths[worse] = G.forward_lengths(trial[worse], self.geo)
                new_cost[worse] = np.sum((trial_lengths[worse] - target[worse]) ** 2, axis=1)
            accepted = new_cost <= old_cost
            pose[rows[accepted]] = trial[accepted]
            lengths[rows[accepted]] = trial_lengths[accepted]
        self.last_residual_mm = np.linalg.norm(lengths - L, axis=1)
        self.last_failures = int(np.sum(self.last_residual_mm > 1e-6))
        self.last_iterations = iteration + 1
        return pose


# =====================================================================
# 评估（已写好，不需要改）
# =====================================================================
def build_test_machines(n_pose=N_POSE, seed=SEED):
    """10 个留出机构，与主程序同种子，保证可比。"""
    out = []
    for j in range(N_MACH):
        mp = G.make_machine(np.random.default_rng(seed + 700 + 20 + j), 0.01)
        gj = G.build_geometry(mp)
        P = G.sample_valid_poses(gj, n_pose, np.random.default_rng(seed + 5000 + j))
        pool = G.sample_valid_poses(gj, REF_POOL, np.random.default_rng(seed + 9000 + j))
        out.append({"params": mp, "geo": gj, "P": P,
                    "L": G.forward_lengths(P, gj), "pool": pool})
    return out


def evaluate(n_pose=N_POSE, n_ref=N_REF, verbose=True):
    machines = build_test_machines(n_pose)
    et, ep, ei, per_sample_ms = [], [], [], []
    calib_s, dims = [], []
    for i, m in enumerate(machines):
        idx = np.random.default_rng(SEED + 30000 + i).choice(REF_POOL, n_ref, replace=False)
        ref = m["pool"][idx]
        refL = G.forward_lengths(ref, m["geo"])

        t0 = time.time()
        solver = CalibratedGeometrySolver(G.PRESET_V2, ref, refL)
        t0 = time.perf_counter()
        q = np.atleast_2d(solver.predict(m["L"]))
        dt = time.perf_counter() - t0

        per_sample_ms.append(dt * 1000.0 / max(len(m["L"]), 1))
        calib_s.append(getattr(solver, "calib_seconds", 0.0))
        dims.append(len(getattr(solver, "calibrated_keys", [])))

        et.append(M.e_theta(m["P"], q))
        ep.append(M.e_t(m["P"], q))
        ei.append(M.err_index(m["P"], q))
        if verbose:
            print(f"  机构{i:02d}  err_index={ei[-1].mean():.6f}  "
                  f"标定 {calib_s[-1]:.2f}s  解算 {per_sample_ms[-1]:.3f} ms/样本")

    et, ep, ei = map(np.concatenate, (et, ep, ei))
    return {
        "method": "几何标定 + 物理解算",
        "n_ref": n_ref,
        "n_machines": N_MACH,
        "n_pose": n_pose,
        "calibrated_dim": sorted(set(dims)),
        "calib_seconds_mean": float(np.mean(calib_s)),
        "solve_ms_per_sample_mean": float(np.mean(per_sample_ms)),
        "metrics": {
            "e_theta_mean": float(et.mean()),
            "e_theta_p95": float(np.percentile(et, 95)),
            "e_t_mean": float(ep.mean()),
            "e_t_p95": float(np.percentile(ep, 95)),
            "err_index_mean": float(ei.mean()),
            "err_index_p95": float(np.percentile(ei, 95)),
        },
        "reference": {"baseline_nominal_net": 0.4801, "current_solution": 0.0386},
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("几何标定 + 物理解算评估")
    print("=" * 60)
    res = evaluate()
    m = res["metrics"]
    print(f"\n标定维度 {res['calibrated_dim']}  标定 {res['calib_seconds_mean']:.2f}s  "
          f"解算 {res['solve_ms_per_sample_mean']:.3f} ms/样本")
    print(f"e_theta={m['e_theta_mean']:.6f}°  e_t={m['e_t_mean']:.6f}mm  "
          f"err_index={m['err_index_mean']:.6f}")
    print(f"对照：基线 0.4801 / 当前方案 0.0386")
    verdict = ("优于当前方案，NN 方案需重估" if m["err_index_mean"] < 0.0386
               else "未优于当前方案")
    res["conclusion"] = verdict
    print(f"结论：{verdict}")

    with open(OUT_DIR / "calib_eval.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n已写入 {OUT_DIR / 'calib_eval.json'}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
