#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compensation.py — 00_common — 补偿算法对比的公共件。

对比对象：2024 年以来发表的补偿算法（神经网络补偿 / 传动与运动补偿 / 数学补偿），以及本文方法。
三条规则（对比实验报告里同样写明）：

  规则一  所有方法都以训练了 6 小时后冻结的名义网络 G 为起点：每个方法 = G + 该方法的补偿步骤。
          G 的输出作该方法的输入或迭代初值，G 的权重作有网络的方法的初始化。
  规则二  等训练时间：每个方法在 G 之上新增的训练 / 辨识时间，10 台机器合计不超过
          BUDGET_TOTAL_S = 7.5 s + 10 × 3 ms（本文：残差网预训练 7.5 s，每台适配 3 ms）。
  规则三  论文不动：本文件只增不改，不改 protocol.py 的现有函数，不改 04_算法（只导入）。

两张考卷
  场景 A  10 台几何扰动机（几何参数 ±1%），与论文主表同一批机器、同一批参考对。
  场景 B  另 10 台机器：几何扰动 + 传动误差（六根杆零位偏差 + 丝杠比例误差）。
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import protocol as P  # noqa: E402  把 04_算法 加进 sys.path，并提供几何、指标、名义考卷
from core import geometry as G  # noqa: E402
from core import net as N  # noqa: E402
from eval_noise import inject_noise  # noqa: E402
from modules.adapt import adapt_from_measurements  # noqa: E402
from solve import SEED, UncertaintySolver, build_test_machines, load_delivery_weights  # noqa: E402

# ---- 规则二：时间预算。取本文方法的实测值：残差网预训练（全部机器共用一次）+ 每台机器的适配 ----
N_MACHINES = 10
_RUNTIME_JSON = HERE.parent / "results" / "runtime.json"
_ours_runtime = (json.loads(_RUNTIME_JSON.read_text(encoding="utf-8"))["methods"]["ours_residual"]
                 if _RUNTIME_JSON.exists() else {"training_seconds": 7.5, "prep_ms_per_machine": 3.0})
BUDGET_TRAIN_S = float(_ours_runtime["training_seconds"])                  # 7.52 s
BUDGET_ADAPT_S = float(_ours_runtime["prep_ms_per_machine"]) / 1000.0      # 3.0 ms
BUDGET_TOTAL_S = BUDGET_TRAIN_S + N_MACHINES * BUDGET_ADAPT_S              # 每个方法 10 台机器合计的上限
BUDGET_TOLERANCE = 1.01                                                    # 计时抖动留 1% 余量（所有方法一视同仁）

# ---- 场景 B：传动误差（幅值为假设值，报告里写明） ----
SEED_B = 20261116
OFFSET_MM = 0.2                           # 六根杆零位偏差，均匀分布 ±0.2 mm
SCALE_REL = 2e-4                          # 丝杠比例误差，均匀分布 ±0.02 %

IDENT_KEYS = ["R", "r", "D", "d", "Upper2gd", "Upper2ht", "Cen_X", "Cen_Y"]
SCENARIOS = ("A", "B")
ROD_SIGMAS = (0.02, 0.05, 0.1)
REF_COUNTS = (10, 20, 50, 100, 200)

_CACHE = {}


# =====================================================================
# 规则一：名义网络 G
# =====================================================================
def nominal_weights():
    if "W" not in _CACHE:
        _CACHE["W"] = load_delivery_weights()
    return _CACHE["W"]


def g_predict(L):
    """名义网络 G 的输出：[N,6] 杆长（mm）-> [N,6] 位姿（[RX,RY,RZ,X,Y,Z]）。"""
    return N.forward(np.atleast_2d(np.asarray(L, dtype=float)), nominal_weights())


def count_parameters(W=None):
    W = nominal_weights() if W is None else W
    return int(sum(w.size for w in W["W"].values()) + sum(b.size for b in W["b"].values()))


# G 的输入输出归一化（与 core.net.forward 相同）与分层权重，供以 G 为初始化的方法使用
def norm_input(L, W=None):
    W = nominal_weights() if W is None else W
    return 2.0 * (np.asarray(L, dtype=float) - W["ipt_lo"]) / W["ipt_span"] - 1.0


def to_norm_target(pose, W=None):
    W = nominal_weights() if W is None else W
    return (np.asarray(pose, dtype=float) - W["opt_sum"] / 2.0) * 2.0 / W["opt_span"]


def from_norm_target(a, W=None):
    W = nominal_weights() if W is None else W
    return np.asarray(a, dtype=float) * W["opt_span"] / 2.0 + W["opt_sum"] / 2.0


def g_layers(W=None):
    """G 的 5 层权重与偏置：([in,out]×5, [out]×5)。"""
    W = nominal_weights() if W is None else W
    n = W["nlayers"]
    return [np.array(W["W"][k], dtype=float) for k in range(1, n + 1)], [np.array(W["b"][k], dtype=float).ravel() for k in range(1, n + 1)]


# =====================================================================
# 机器、参考测量、测试输入
# =====================================================================
def _measure(L, off, sca):
    """传感器读到的杆长：比例误差 + 零位偏差。场景 A 的 off、sca 全为零。"""
    return (1.0 + sca) * L + off


def load_machines(scenario="A"):
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario 只能是 {SCENARIOS}")
    key = ("machines", scenario)
    if key not in _CACHE:
        if scenario == "A":
            _CACHE[key] = P.load_machines()
        else:
            out = []
            for j, m in enumerate(build_test_machines(5000, seed=SEED_B, n_mach=N_MACHINES)):
                rng = np.random.default_rng(SEED_B + 12345 + j)
                m["offset"] = rng.uniform(-OFFSET_MM, OFFSET_MM, 6)
                m["scale"] = rng.uniform(-SCALE_REL, SCALE_REL, 6)
                m["L"] = _measure(m["L"], m["offset"], m["scale"])
                out.append(m)
            _CACHE[key] = out
    return _CACHE[key]


def scenario_seed(scenario):
    return SEED_B if scenario == "B" else SEED


def pairs(m, i, n=20, repeat=None, noise=None, seed=SEED):
    """第 i 台机器的 n 组成对参考测量 (参考位姿, 传感器读到的杆长)。

    抽取种子与论文一致（seed+30000+i，噪声对照每次抽取再加 repeat*100000）；
    n=20、repeat=None 时与 protocol.ref_indices(i) 给出同一批参考对。
    noise=(位置σ mm, 角度σ 度, 杆长σ mm) 只加在参考测量上。
    """
    rep = 0 if repeat is None else repeat * 100000
    idx = np.random.default_rng(seed + 30000 + i + rep).choice(len(m["pool"]), n, replace=False)
    ref = m["pool"][idx]
    L = _measure(G.forward_lengths(ref, m["geo"]), m.get("offset", 0.0), m.get("scale", 0.0))
    if noise is not None and any(noise):
        ref, L = inject_noise(ref, L, *noise, np.random.default_rng(seed + 40000 + i + rep))
    return ref, L


def test_lengths(m, i, sigma=0.0, draw=0, seed=SEED):
    """测试位姿的实测杆长；sigma>0 时逐通道加高斯噪声（种子 seed+60000+i+draw*100000）。"""
    if not sigma:
        return m["L"]
    return m["L"] + np.random.default_rng(seed + 60000 + i + draw * 100000).normal(0.0, sigma, m["L"].shape)


def machine_inputs(scenario="A", n_ref=20, reference_noise=None, test_noise_mm=0.0, draw=0):
    """一个配置下 10 台机器的全部输入：参考对、测试杆长、真值位姿。方法只应看到前三项。"""
    seed = scenario_seed(scenario)
    rep = draw if (reference_noise is not None and any(reference_noise)) else None
    out = []
    for i, m in enumerate(load_machines(scenario)):
        ref, L = pairs(m, i, n_ref, repeat=rep, noise=reference_noise, seed=seed)
        out.append({"machine": i, "ref_poses": ref, "ref_lengths": L,
                    "L_test": test_lengths(m, i, test_noise_mm, draw, seed), "P_true": m["P"],
                    "identify_offsets": scenario == "B"})     # 问题设定的一部分：这台机器有没有杆长零位误差，各方法同等获得
    return out


# =====================================================================
# 物理解算与辨识（复用 04_算法 的几何与迭代）
# =====================================================================
def newton(geo, L, pose0, max_iter=25, tol=1e-8, lengths_fn=None):
    """批量 Newton 解算，迭代与 04_算法 CalibratedGeometrySolver.predict 相同，初值由 pose0 给出
    （规则一：初值取 G 的输出）。lengths_fn(pose) 给出杆长，省略时用 G.forward_lengths(pose, geo)。
    返回 (位姿, 失败数, 迭代轮数)。"""
    L = np.atleast_2d(np.asarray(L, dtype=float))
    pose = np.array(pose0, dtype=float, copy=True)
    if len(L) == 0:
        return pose, 0, 0
    f = lengths_fn if lengths_fn is not None else (lambda p: G.forward_lengths(p, geo))
    iteration = 0
    for iteration in range(max_iter):
        lengths = f(pose)
        residual = lengths - L
        active = np.linalg.norm(residual, axis=1) > tol
        if not active.any():
            break
        x, r, y = pose[active], residual[active], lengths[active]
        J = np.empty((len(x), 6, 6))
        for k in range(6):
            shifted = x.copy()
            shifted[:, k] += 1e-4
            J[:, :, k] = (f(shifted) - y) / 1e-4
        try:
            delta = np.linalg.solve(J, -r[..., None])[..., 0]
        except np.linalg.LinAlgError:
            delta = np.array([np.linalg.lstsq(j, -v, rcond=1e-10)[0] for j, v in zip(J, r)])
        fraction = np.ones(len(x))
        old_cost = np.sum(r * r, axis=1)
        trial = x + delta
        new_cost = np.sum((f(trial) - L[active]) ** 2, axis=1)
        for _ in range(10):
            worse = new_cost > old_cost
            if not worse.any():
                break
            fraction[worse] *= 0.5
            trial[worse] = x[worse] + fraction[worse, None] * delta[worse]
            new_cost[worse] = np.sum((f(trial[worse]) - L[active][worse]) ** 2, axis=1)
        accepted = new_cost <= old_cost
        x[accepted] = trial[accepted]
        pose[active] = x
    final = np.linalg.norm(f(pose) - L, axis=1)
    return pose, int(np.sum(final > 1e-6)), int(iteration + 1)


# ---- 一般化铰点几何：12 个铰点坐标任意（42 参数模型的被辨识对象）----
def nominal_hinges():
    """名义铰点坐标：平台系 A [6,3]、基座系 B [6,3]（由 04_算法 的名义几何导出）。"""
    g = G.build_geometry(G.PRESET_V2)
    A = np.hstack([g["r_Mat"][:, :2] + np.array([g["cx"], g["cy"]]), np.full((6, 1), g["z_off"])])
    return A, g["Base_pos"].copy()


def general_lengths(pose, A, B, offsets=None):
    """任意铰点坐标下的杆长：位姿 [N,6] -> [N,6]。旋转矩阵与平移的写法与 04_算法 forward_lengths 相同：
    平移 [X,Y,Z] 定义在机体系，先与平台系铰点坐标 A 相加，再整体被 R 旋转。"""
    P = np.atleast_2d(np.asarray(pose, dtype=float))
    c1, s1 = G._cosd(P[:, 0]), G._sind(P[:, 0])
    c2, s2 = G._cosd(P[:, 1]), G._sind(P[:, 1])
    c3, s3 = G._cosd(P[:, 2]), G._sind(P[:, 2])
    R = np.empty((len(P), 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 0, 2] = c2 * c3, c2 * s3, s2
    R[:, 1, 0], R[:, 1, 1], R[:, 1, 2] = s1 * s2 * c3 - c1 * s3, c1 * c3 + s1 * s2 * s3, -s1 * c2
    R[:, 2, 0], R[:, 2, 1], R[:, 2, 2] = -c1 * s2 * c3 - s1 * s3, s1 * c3 - c1 * s2 * s3, c1 * c2
    S = P[:, None, 3:6] + A[None]
    L = np.linalg.norm(np.einsum("noi,npi->npo", R, S) - B[None], axis=2)
    return L if offsets is None else L + offsets


def identify_hinges(ref_poses, ref_lengths, ridge=1e-4, with_offsets=True, hinge_bound=50.0, offset_bound=5.0):
    """42 参数标定（Liang 等 2024；Yu 等 2024 的 42 参数模型）：12 个铰点坐标 + 6 个杆长零位。

    20 组参考测量（120 个方程）不足以约束 42 个未知量的全部方向，所以对“相对名义值的偏离”加岭惩罚
    （岭系数 ridge，单位 mm 的残差平方和里每毫米偏离罚 ridge·Δ²），不可辨识的方向取最靠近名义值的解。
    返回 (A, B, offsets, info)。"""
    from scipy.optimize import least_squares
    A0, B0 = nominal_hinges()
    x0 = np.concatenate([A0.ravel(), B0.ravel(), np.zeros(6)])
    n_h = 36
    span = np.concatenate([np.full(n_h, hinge_bound), np.full(6, offset_bound)])
    lo, hi = x0 - span, x0 + span
    if not with_offsets:
        lo[36:], hi[36:] = 0.0, 0.0
    s_ridge = np.sqrt(ridge)

    def lengths(x):
        A, B, off = x[:18].reshape(6, 3), x[18:36].reshape(6, 3), x[36:42]
        return lambda p: general_lengths(p, A, B, off)

    def residual(x):
        return np.concatenate([(lengths(x)(ref_poses) - ref_lengths).ravel(), s_ridge * (x - x0)])

    t0 = time.perf_counter()
    fit = least_squares(residual, x0, bounds=(lo, hi), jac="3-point", ftol=1e-12, xtol=1e-12, gtol=1e-11, max_nfev=600)
    info = {"success": bool(fit.success), "nfev": int(fit.nfev), "fit_seconds": time.perf_counter() - t0,
            "rms_mm": float(np.sqrt(np.mean((lengths(fit.x)(ref_poses) - ref_lengths) ** 2)))}
    return fit.x[:18].reshape(6, 3), fit.x[18:36].reshape(6, 3), fit.x[36:42], info


def _fit_lengths(ref_poses, ref_lengths, keys, with_offsets, weight=None):
    """杆长域加权最小二乘辨识。x 前 len(keys) 维是几何参数（按 1% 或 1 mm 缩放），后 6 维是杆长零位（按 0.5 mm 缩放）。
    返回 (params, offsets, info)。"""
    from scipy.optimize import least_squares
    base = G.PRESET_V2
    init = np.array([base[k] for k in keys])
    scales = np.maximum(np.abs(init) * 0.01, 1.0)
    off_scale = 0.5
    n_k, n_o = len(keys), 6 if with_offsets else 0
    w = np.ones(np.asarray(ref_lengths).size) if weight is None else np.asarray(weight, float).ravel()

    def params_at(x):
        p = dict(base)
        p.update(zip(keys, init + x[:n_k] * scales))
        return p

    def residual(x):
        r = (G.forward_lengths(ref_poses, G.build_geometry(params_at(x))) - ref_lengths).ravel()
        if n_o:
            r = r + np.tile(x[n_k:] * off_scale, len(ref_poses))      # 残差按位姿逐行排列，每行六根杆
        return w * r

    fit = least_squares(residual, np.zeros(n_k + n_o), bounds=(-10.0, 10.0), jac="3-point",
                        ftol=1e-12, xtol=1e-12, gtol=1e-11, max_nfev=150 * (1 + int(with_offsets)))
    offsets = fit.x[n_k:] * off_scale if n_o else np.zeros(6)
    info = {"success": bool(fit.success), "nfev": int(fit.nfev), "rms_mm": float(np.sqrt(np.mean((fit.fun / w) ** 2)))}
    return params_at(fit.x), offsets, info


def identify(ref_poses, ref_lengths, keys=IDENT_KEYS, with_offsets=False, weight=None):
    """几何参数辨识（本文标定路径的做法：杆长域残差，信赖域最小二乘）。
    with_offsets=True 时同时辨识六根杆的零位偏差（场景 B）。"""
    return _fit_lengths(ref_poses, ref_lengths, keys, with_offsets, weight)


# =====================================================================
# 打分与落盘
# =====================================================================
def score_run(inputs, preds, fit_seconds=None, predict_seconds=None, per_machine_extra=None, dump=None,
              frame="core"):
    """一个配置下的结果：逐台指标 + 10 台合并的均值与 P95。preds[i] 是第 i 台机器测试位姿的预测位姿。
    frame='user' 时 preds 必须是使用方坐标，真值先换算再按同一口径打分。
    dump 给名字时，把逐位姿的真值/预测/机器号/输入存成 npz（统一分区评价用）。"""
    from core import metrics as M
    from core import frame as Fm
    per, et, ep, ei = [], [], [], []
    for k, (inp, pred) in enumerate(zip(inputs, preds)):
        pred = np.atleast_2d(np.asarray(pred, dtype=float))
        Ptrue = Fm.to_user(inp["P_true"]) if frame == "user" else inp["P_true"]
        if pred.shape != Ptrue.shape:
            raise ValueError(f"机器 {inp['machine']}：预测形状 {pred.shape} != 真值 {Ptrue.shape}")
        row = P.score(Ptrue, pred)
        row["machine"] = inp["machine"]
        if fit_seconds is not None:
            row["fit_seconds"] = float(fit_seconds[k])
        if predict_seconds is not None:
            row["predict_seconds"] = float(predict_seconds[k])
        if per_machine_extra is not None:
            row.update(per_machine_extra[k])
        per.append(row)
        et.append(M.e_theta(Ptrue, pred))
        ep.append(M.e_t(Ptrue, pred))
        ei.append(M.err_index(Ptrue, pred))
    et, ep, ei = map(np.concatenate, (et, ep, ei))
    if dump:
        root = Path(os.environ.get("REGION_DUMP_DIR", HERE.parent / "21_user_frame" / "results" / "perpose"))
        root.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            root / f"{dump}.npz",
            P_true=np.vstack([(Fm.to_user(i["P_true"]) if frame == "user" else np.atleast_2d(i["P_true"]))
                              for i in inputs]),
            P_pred=np.vstack([np.atleast_2d(p, dtype=float) for p in preds]),
            machine=np.concatenate([np.full(len(np.atleast_2d(i["P_true"])), i["machine"]) for i in inputs]),
            L_test=np.vstack([np.atleast_2d(i["L_test"]) for i in inputs]),
            ref_poses=np.vstack([np.atleast_2d(i["ref_poses"]) for i in inputs]),
            ref_lengths=np.vstack([np.atleast_2d(i["ref_lengths"]) for i in inputs]),
        )
    out = {"per_machine": per,
           "pooled": {"e_theta_mean": float(et.mean()), "e_theta_p95": float(np.percentile(et, 95)),
                      "e_t_mean": float(ep.mean()), "e_t_p95": float(np.percentile(ep, 95)),
                      "err_index_mean": float(ei.mean()), "err_index_p95": float(np.percentile(ei, 95))}}
    if fit_seconds is not None:
        out["fit_seconds_total"] = float(np.sum(fit_seconds))
    if predict_seconds is not None:
        out["predict_seconds_total"] = float(np.sum(predict_seconds))
    return out


def config_name(scenario, n_ref=20, reference_noise=None, test_noise_mm=0.0, draw=0):
    pos, ang, rod = reference_noise if reference_noise else (0.0, 0.0, 0.0)
    tag = f"{scenario}_n{n_ref}"
    if any(reference_noise or (0, 0, 0)):
        tag += f"_ref{pos:g}_{ang:g}_{rod:g}"
    if test_noise_mm:
        tag += f"_test{test_noise_mm:g}"
    return tag + (f"_d{draw}" if draw else "")


def save(method_dir, filename, doc):
    """写 results/<filename>.json；NaN 直接报错（不允许把 NaN 写进结果）。"""
    out = Path(method_dir) / "results"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{filename}.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    return path


class Timer:
    """累计一段处理的墙钟时间。"""

    def __init__(self):
        self.seconds = 0.0

    def __enter__(self):
        self._t = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds += time.perf_counter() - self._t
        return False


# =====================================================================
# 本文方法（按规则一从 G 起步）
# =====================================================================
def ours_residual_state():
    """本文残差路径的预训练残差网（来自 04_算法 的随包模型，未适配）。"""
    if "solver" not in _CACHE:
        _CACHE["solver"] = UncertaintySolver.load()
    return _CACHE["solver"]


def ours_residual_fit_predict(inputs, strategy="last_hidden"):
    """本文残差路径：G 冻结 + 预训练残差网 + 20 组参考测量上的末隐层适配。返回每台机器的预测位姿与耗时。"""
    src = ours_residual_state()
    preds, fit_s, pred_s = [], [], []
    for inp in inputs:
        model = src.residual.clone()
        with Timer() as t:
            adapt_from_measurements(model, inp["ref_poses"], inp["ref_lengths"], W=src.W, lam=0.03, strategy=strategy)
        fit_s.append(t.seconds)
        with Timer() as t:
            q0 = N.forward(inp["L_test"], src.W)
            preds.append(q0 + model.predict_delta(inp["L_test"], q0))
        pred_s.append(t.seconds)
    return preds, fit_s, pred_s


def ours_calibration_fit_predict(inputs, with_offsets=False):
    """本文标定路径：杆长域最小二乘辨识 + Newton 解算；按规则一，Newton 的初值取 G 的输出。"""
    preds, fit_s, pred_s, fails, extra = [], [], [], 0, []
    for inp in inputs:
        with Timer() as t:
            params, offsets, info = identify(inp["ref_poses"], inp["ref_lengths"], with_offsets=with_offsets)
        fit_s.append(t.seconds)
        L = inp["L_test"] - offsets                      # 零位偏差折算回杆长
        with Timer() as t:
            pose, failed, iters = newton(G.build_geometry(params), L, g_predict(inp["L_test"]))
        pred_s.append(t.seconds)
        fails += failed
        preds.append(pose)
        extra.append({"failed_solves": failed, "newton_iterations": iters, "calib_nfev": info["nfev"]})
    return preds, fit_s, pred_s, {"failed_solves_total": int(fails), "per_machine": extra}


# =====================================================================
# 所有方法共用的实验配置
# =====================================================================
REF_NOISE_SCENARIOS = (("position_only", (0.05, 0.0, 0.0)), ("angle_only", (0.0, 0.01, 0.0)),
                       ("rod_only", (0.0, 0.0, 0.1)), ("combined", (0.05, 0.01, 0.1)),
                       ("max_reference_noise", (0.1, 0.01, 0.1)))
DRAWS = 5


def suite_configs():
    """每个方法都跑同一套配置：(场景, 参考测量数, 参考噪声, 测试杆长噪声σ, 抽取序号, 标签)。

    主结果 1 项；参考测量数 4 项；参考测量噪声 5 场景 × 5 次抽取；实测杆长噪声 3 档 × 5 次抽取；
    场景 B 主结果 1 项，以及场景 B 叠加最恶劣参考噪声 5 次抽取。共 51 项。
    """
    cfg = [("A", 20, None, 0.0, 0, "main")]
    cfg += [("A", n, None, 0.0, 0, f"refcount{n}") for n in REF_COUNTS if n != 20]
    cfg += [("A", 20, nz, 0.0, d, f"refnoise_{name}") for name, nz in REF_NOISE_SCENARIOS for d in range(1, DRAWS + 1)]
    cfg += [("A", 20, None, s, d, f"testnoise_{s:g}") for s in ROD_SIGMAS for d in range(1, DRAWS + 1)]
    cfg += [("B", 20, None, 0.0, 0, "scenarioB")]
    worst = REF_NOISE_SCENARIOS[-1]
    cfg += [("B", 20, worst[1], 0.0, d, f"scenarioB_refnoise_{worst[0]}") for d in range(1, DRAWS + 1)]
    return cfg


MAIN_CONFIG = ("A", 20, None, 0.0, 0, "main")


def run_record(cfg):
    """配置的可读记录。"""
    scenario, n_ref, noise, test_noise, draw, tag = cfg
    return {"tag": tag, "config": config_name(scenario, n_ref, noise, test_noise, draw), "scenario": scenario,
            "n_reference": n_ref, "reference_noise": dict(zip(("pos_mm", "ang_deg", "rod_mm"), noise or (0, 0, 0))),
            "test_noise_mm": test_noise, "draw": draw}


def within_budget(train_seconds):
    """规则二：10 台机器合计的训练 / 辨识时间不超过预算（计时抖动留 BUDGET_TOLERANCE 的余量）。"""
    return bool(train_seconds <= BUDGET_TOTAL_S * BUDGET_TOLERANCE)


def _plain(v):
    """把 numpy 标量、数组转成可写进 JSON 的 Python 类型。"""
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, Path):
        return str(v)
    return v


# =====================================================================
# 逐台机器“适配 -> 预测”的方法：通用运行流程
# =====================================================================
def run_suite(method_dir, filename, fit_predict, family, source, g_role, notes, label=None, cfgs=None,
              parameters=None, extra=None, offline_train_seconds=0.0, frame="core"):
    """对一套配置逐个运行并写 results/<filename>.json。

    fit_predict(inp) -> dict：
        pose            [5000,6] 测试位姿的预测位姿
        fit_seconds     这台机器上的训练 / 辨识时间（计入规则二的预算）
        predict_seconds 推理时间（只用于报告）
        extra           这台机器的附加记录（可选）
    方法只应使用 inp 的 ref_poses、ref_lengths、L_test、identify_offsets；P_true 只在公共件里用于打分。
    offline_train_seconds 是全部机器共用的一次性离线训练时间（每个配置各计一次）。
    """
    cfgs = list(suite_configs() if cfgs is None else cfgs)
    runs = []
    for c in cfgs:
        inputs = machine_inputs(*c[:5])
        preds, fit_s, pred_s, ext = [], [], [], []
        for inp in inputs:
            out = fit_predict(inp)
            preds.append(np.asarray(out["pose"], dtype=float))
            fit_s.append(float(out["fit_seconds"]))
            pred_s.append(float(out["predict_seconds"]))
            ext.append(out.get("extra", {}))
        rec = run_record(c)
        dump = f"{filename}__{rec['config']}" if os.environ.get("REGION_DUMP") == "1" else None
        run = score_run(inputs, preds, fit_s, pred_s, ext, dump=dump, frame=frame)
        run.update(rec)
        run["offline_train_seconds"] = float(offline_train_seconds)
        run["train_seconds"] = run["fit_seconds_total"] + offline_train_seconds
        run["within_budget"] = within_budget(run["train_seconds"])
        runs.append(run)
        print(f"  {run['config']:<44} err_index={run['pooled']['err_index_mean']:.6f}  "
              f"训练 {run['train_seconds']:.3f}s{'（超预算）' if not run['within_budget'] else ''}", flush=True)
    doc = _plain({"method": filename, "label": label or filename, "family": family, "source": source, "g_role": g_role,
                  "notes": notes, "parameters": parameters, "budget_total_seconds": BUDGET_TOTAL_S,
                  "extra": extra, "runs": runs})
    path = save(method_dir, filename, doc)
    print(f"-> {path}")
    return doc
