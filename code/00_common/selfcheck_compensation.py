# -*- coding: utf-8 -*-
"""公共件自检（只读 04_算法，不写任何结果）：
1) 参考对与论文口径一致（n=20 时与 protocol.ref_indices 相同）；
2) 从 G 的输出起步的 Newton 与 04_算法 从零位姿起步的解算结果一致；
3) 本文标定路径（杆长域辨识）复现 1.86e-11；
4) 场景 B 机器生成正确：只含零位偏差时，带零位辨识的标定回到机器精度，不带零位的辨识回不到；
5) 用真实参数做标定回到 0。"""
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compensation as C  # noqa: E402
import protocol as P  # noqa: E402
from core import geometry as G  # noqa: E402
from modules.calibration_solver import CalibratedGeometrySolver  # noqa: E402

machines = C.load_machines("A")
print("G 参数量:", C.count_parameters())

# 1) 参考对
for i in (0, 3, 9):
    ref, L = C.pairs(machines[i], i, 20)
    ref0 = machines[i]["pool"][P.ref_indices(i)]
    print(f"1) 机器 {i}: 参考位姿与 protocol.ref_indices 一致:", np.array_equal(ref, ref0),
          "| 杆长与 04_算法 正解一致:", np.allclose(L, G.forward_lengths(ref0, machines[i]["geo"]), atol=0, rtol=0))

# 2) + 3) 标定：从 G 起步 vs 04_算法 从零位姿起步
worst, t_g = 0.0, []
for i, m in enumerate(machines):
    ref, L = C.pairs(m, i, 20)
    cs = CalibratedGeometrySolver(G.PRESET_V2, ref, L)
    q0 = cs.predict(m["L"])
    t = time.perf_counter()
    q1, failed, iters = C.newton(cs.geo, m["L"], C.g_predict(m["L"]))
    t_g.append(time.perf_counter() - t)
    worst = max(worst, float(np.abs(q1 - q0).max()))
    if i == 0:
        print(f"2) 机器 0: 从 G 起步 Newton 迭代 {iters} 轮，失败 {failed}；与零位姿起步的最大位姿差（见下）")
print(f"2) 10 台机器：两种初值的解最大位姿差 = {worst:.3e}（deg / mm）  从 G 起步解算 {1000 * np.mean(t_g):.1f} ms / 台")

inputs = C.machine_inputs("A", 20)
preds, fit_s, pred_s, ext = C.ours_calibration_fit_predict(inputs)
run = C.score_run(inputs, preds, fit_s, pred_s, ext["per_machine"])
print(f"3) 本文标定路径（从 G 起步）: err_index = {run['pooled']['err_index_mean']:.3e}，"
      f"辨识 {1000 * np.mean(fit_s):.1f} ms / 台，失败 {ext['failed_solves_total']}")

# 4) 场景 B
mb = C.load_machines("B")
print("4) 场景 B 机器 0: 零位偏差(mm) =", np.round(mb[0]["offset"], 3), "比例误差 =", np.array2string(mb[0]["scale"], precision=6))
inb = C.machine_inputs("B", 20)
p0, f0, s0, ext_b0 = C.ours_calibration_fit_predict(inb, with_offsets=False)
r0 = C.score_run(inb, p0, f0, s0)
preds_b, fit_b, _, ext_b1 = C.ours_calibration_fit_predict(inb, with_offsets=True)
r1 = C.score_run(inb, preds_b, fit_b)
print(f"   不辨识零位: err_index = {r0['pooled']['err_index_mean']:.6f}；辨识零位（14 个量）: err_index = {r1['pooled']['err_index_mean']:.3e}，"
      f"辨识 {1000 * np.mean(fit_b):.1f} ms / 台")

# 5) 真实参数（还原传感器读数：真实杆长 = (读数 - 零位) / (1 + 比例)）
m = mb[0]
pose, failed, _ = C.newton(m["geo"], (m["L"] - m["offset"]) / (1.0 + m["scale"]), C.g_predict(m["L"]))
from core import metrics as M  # noqa: E402
print(f"5) 用真实参数解算: err_index = {M.err_index(m['P'], pose).mean():.3e}，失败 {failed}")
