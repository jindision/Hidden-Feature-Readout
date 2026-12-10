#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""verify_results.py — 复核论文主表、消融表与逐位姿归档。

不重新训练、不重新拟合，只读取随包的 JSON 与 NPZ：
  1. 主表/消融表的关键数字是否与论文一致；
  2. 用逐位姿 P_true / P_pred 重算 e_theta、e_t、err_index，
     与 JSON 中的均值逐项对照；
  3. 所有方法的 P_true 是否完全一致、位姿数是否为 50,000。

用法（在本目录下）：
    python verify_results.py
    python main.py --verify
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
sys.path.insert(0, str(CODE))
from core import metrics as M  # noqa: E402

RES = CODE / "21_user_frame" / "results"
MAIN = json.loads((RES / "main_user.json").read_text(encoding="utf-8"))
ABL = json.loads((RES / "ablation_user.json").read_text(encoding="utf-8"))

# 论文主表（四舍五入到 4 位）；键与 main_user.json 的 methods 一致。
EXPECTED_MAIN = {
    "g":           (0.4800, 0.0912, 4.6219),
    "ours":        (0.0205, 0.0136, 0.1413),
    "affine_user": (0.0229, 0.0149, 0.1566),
    "svr_user":    (0.0424, 0.0351, 0.2065),
    "tl_all":      (0.0519, 0.0311, 0.3785),
    "tl_last":     (0.0748, 0.0472, 0.4958),
    "dev":         (0.0269, 0.0181, 0.1804),
}

# 论文消融表（四舍五入到 4 位）。
EXPECTED_ABL = {
    "full":        0.0205,
    "no_products": 0.0229,
    "no_block":    0.0226,
    "no_hidden":   0.0229,
    "no_output":   0.0251,
    "fixed_lambda": 0.0216,
}

TOL = 6e-5          # 允许 4 位小数舍入误差
POSE_TOL = 1e-9     # JSON 与逐位姿重算的均值应几乎相同


def _close(a, b, tol=TOL):
    return abs(float(a) - float(b)) <= tol


def main():
    errors = []
    rows = []

    # ---- 1. 主表数字 ----
    methods = MAIN.get("methods", {})
    for key, (err_exp, th_exp, t_exp) in EXPECTED_MAIN.items():
        if key not in methods:
            errors.append(f"main_user.json 缺少方法 {key}")
            continue
        m = methods[key]
        if not (_close(m["err"], err_exp) and _close(m["e_theta"], th_exp) and _close(m["e_t"], t_exp)):
            errors.append(
                f"主表 {key}: JSON=({m['err']:.6f}, {m['e_theta']:.6f}, {m['e_t']:.6f}) "
                f"论文=({err_exp}, {th_exp}, {t_exp})")
        rows.append((key, m["err"], m["e_theta"], m["e_t"]))

    # ---- 2. 消融表数字 ----
    for key, exp in EXPECTED_ABL.items():
        if key not in ABL:
            errors.append(f"ablation_user.json 缺少键 {key}")
        elif not _close(ABL[key], exp):
            errors.append(f"消融 {key}: JSON={ABL[key]:.6f} 论文={exp}")

    if "full" in ABL and "ours" in methods and not _close(ABL["full"], methods["ours"]["err"]):
        errors.append("消融 full 与主表 ours 不一致")
    if "no_hidden" in ABL and "affine_user" in methods and not _close(ABL["no_hidden"], methods["affine_user"]["err"]):
        errors.append("消融 no_hidden 与主表 affine_user 不一致")

    # 论文消融表最后一行“读出替换为梯度训练的偏差网络”用的是主表 dev，
    # 不是 ablation_user.json 里的额外键 gradient；后者只作为归档实验保留。
    if "dev" in methods and not _close(methods["dev"]["err"], 0.0269):
        errors.append("主表 dev 与论文 0.0269 不一致")

    # ---- 3. 逐位姿重算 ----
    per = RES / "perpose"
    ref_true = None
    for key in EXPECTED_MAIN:
        f = per / f"{key}.npz"
        if not f.exists():
            errors.append(f"缺少逐位姿文件 {f.name}")
            continue
        z = np.load(f)
        if "P_true" not in z or "P_pred" not in z:
            errors.append(f"{f.name} 缺少 P_true/P_pred")
            continue
        P_true, P_pred = z["P_true"], z["P_pred"]
        if P_true.shape != (50000, 6) or P_pred.shape != (50000, 6):
            errors.append(f"{f.name} 形状为 {P_true.shape}/{P_pred.shape}，期望 (50000, 6)")
            continue
        if ref_true is None:
            ref_true = P_true
        elif np.max(np.abs(P_true - ref_true)) > 0:
            errors.append(f"{f.name} 的 P_true 与其他方法不一致")

        et = M.e_theta(P_true, P_pred)
        ep = M.e_t(P_true, P_pred)
        ei = M.err_index(P_true, P_pred)
        vals = (float(ei.mean()), float(et.mean()), float(ep.mean()))
        m = methods[key]
        for name, got, exp in (("err_index", vals[0], m["err"]),
                               ("e_theta", vals[1], m["e_theta"]),
                               ("e_t", vals[2], m["e_t"])):
            if abs(got - float(exp)) > POSE_TOL:
                errors.append(f"{key}/{f.name}: 逐位姿重算 {name}={got:.12f}，JSON={float(exp):.12f}")
        rows.append((key, vals[0], vals[1], vals[2]))

    # ---- 打印摘要 ----
    print("主表（JSON 归档；单位：综合误差 / 角度 deg / 位置 mm）")
    print(f"{'method':<14}{'err_index':>12}{'e_theta':>12}{'e_t':>12}")
    for key, err, th, t in rows[:len(EXPECTED_MAIN)]:
        print(f"{key:<14}{err:>12.6f}{th:>12.6f}{t:>12.6f}")
    print("\n消融表")
    for key, exp in EXPECTED_ABL.items():
        print(f"{key:<14}{ABL.get(key, float('nan')):>12.6f}   paper={exp}")
    print(f"\n逐位姿文件：{len(list(per.glob('*.npz')))} 个，每个 50,000 位姿。")

    if errors:
        print("\nFAIL")
        for e in errors:
            print(" -", e)
        return 1
    print("\nPASS: 主表、消融表、逐位姿均值全部与归档一致。")
    return 0


if __name__ == "__main__":
    sys.exit(main())