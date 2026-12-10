#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""benchmark_runtime.py — 同一环境下各方法的运行耗时（论文"运行状态"表的数据来源）。

对每个参与对比的方法量三样，全部在同一台机器、同一批 5000 个测试位姿上：
  训练耗时      学习类方法从零到权重可用的时间。
                torch 基线取各自 results JSON 里的训练日志（三个种子平均）；
                KELM 拟合、CDE-OpL 前两阶段、本方法的残差网预训练在这里现场重训一次计时；
                名义网络 G 在 MATLAB/GPU 上训练，取其训练日志（07_ours/results/nominal_net.json）。
  单机准备耗时  每台机器上线前的一次性开销（本方法：适配 / 标定），10 台机器各测一次取中位数。
  推理耗时      一次批量求解 5000 个位姿，重复若干次取中位数。
没有的环节记 null。
运行（在 对比实验/ 下，机器空闲时）：python 00_common/benchmark_runtime.py  → results/runtime.json
"""
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol as P  # noqa: E402
import torch_baseline as TB  # noqa: E402
from solve import (MODEL_PATH, EVAL_LAM, EVAL_STRATEGY, UncertaintySolver,  # noqa: E402
                   PT, ResidualNet, TRAIN_BATCH, TRAIN_EPOCHS, TRAIN_LR, TRAIN_N_MACHINES,
                   TRAIN_PATIENCE, TRAIN_POSES_PER_MACHINE, TRAIN_TOL_SCALE, SEED)
from modules.calibration_solver import CalibratedGeometrySolver  # noqa: E402

OUT = HERE.parents[0] / "results" / "runtime.json"     # 00_common/ 的上一级是 对比实验/
EXP = HERE.parent
# torch 基线训练时每个进程的线程数：三个种子是并行开的三个进程，DQNN/RNSA 各 1 线程，GraphConv 各 2 线程
TRAIN_THREADS = {"dqn_arma": 1, "rnsa": 1, "graphconv": 2}


def load_module(name, path):
    """按文件路径导入模块（各子文件夹都有 model.py / run.py，不能靠模块名）。"""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def med_ms(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000.0)
    return float(statistics.median(ts))


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t_all = time.time()
    machines = P.load_machines()
    L0 = machines[0]["L"]                                   # 5000 个测试位姿的杆长
    X0 = torch.tensor(P.normalize_rods(L0), dtype=torch.float32)
    R = {}

    def entry(training=None, device=None, note="", prep=None, inference=None):
        return {"training_seconds": training, "training_device": device, "training_note": note,
                "prep_ms_per_machine": prep, "inference_ms": inference}

    # ---- 名义网络 G：训练在 MATLAB/GPU 上，取训练日志 ----
    base = UncertaintySolver()
    g_train = json.loads((EXP / "07_ours" / "results" / "nominal_net.json").read_text(encoding="utf-8"))["training"]
    R["nominal_net"] = entry(g_train["wall_seconds"], g_train["device"],
                             f"{g_train['steps']:,} 步，日志见 nominal_net.json 的 training.source",
                             inference=med_ms(lambda: base.predict(L0), 9))
    print(f"nominal_net 推理 {R['nominal_net']['inference_ms']:.2f} ms / 5000", flush=True)

    # ---- Geometric-FK ----
    sys.path.insert(0, str(EXP / "06_GeometricFK2022" / "code"))
    import kinematics_shim  # noqa: E402
    import yang_solver  # noqa: E402

    def gfk_solve():
        solver = yang_solver.YangFKSolver(kinematics_shim.nominal_geometry(), safeguard=True)
        for k in range(len(L0)):
            solver.solve_home(L0[k])

    R["geometric_fk"] = entry(inference=med_ms(gfk_solve, 2))
    print(f"geometric_fk 推理 {R['geometric_fk']['inference_ms']:.0f} ms / 5000", flush=True)

    # ---- KELM ----
    kelm = load_module("kelm_mod", EXP / "08_KELM2023" / "code" / "kelm.py")
    kcfg = json.loads((EXP / "08_KELM2023" / "results" / "kelm.json").read_text(encoding="utf-8"))["config"]
    poses = P.sample_training_poses(kcfg["n_train"], np.random.default_rng(0))
    Xk, Yk = P.normalize_rods(P.forward_lengths(poses)), P.to_baseline_order(poses)
    R["kelm"] = entry(training=med_ms(lambda: kelm.fit(Xk, Yk, kcfg["sigma_k"], kcfg["C"]), 3) / 1000.0,
                      device="CPU", note=f"闭式拟合，{kcfg['n_train']} 个位姿")
    model = kelm.fit(Xk, Yk, kcfg["sigma_k"], kcfg["C"])
    R["kelm"]["inference_ms"] = med_ms(lambda: kelm.predict(model, P.normalize_rods(L0)), 7)
    print(f"kelm 训练 {R['kelm']['training_seconds']:.2f} s，推理 {R['kelm']['inference_ms']:.2f} ms / 5000", flush=True)

    # ---- 三个 torch 基线 ----
    mq = load_module("dq_model", EXP / "02_Tao2025_dqnn_arma" / "code" / "model.py")
    mr = load_module("rnsa_model", EXP / "03_Hu2025_rnsa_ec" / "code" / "model.py")
    mg = load_module("gc_model", EXP / "05_GraphConv2024" / "code" / "model.py")
    gt = load_module("gc_train", EXP / "05_GraphConv2024" / "train.py")
    graph = gt.build_stewart_graph()
    TORCH = {
        "graphconv": (EXP / "05_GraphConv2024", "graphconv", lambda: mg.GraphConvTransformer(graph),
                      lambda net, X: net(X) * TB.NORM),
        "dqn_arma": (EXP / "02_Tao2025_dqnn_arma", "dqn_arma", mq.DQNNet,
                     lambda net, X: mq.quat_to_pose_t(net(X), TB.NORM[:3])),
        "rnsa": (EXP / "03_Hu2025_rnsa_ec", "rnsa", mr.RNSAEC, lambda net, X: net(X) * TB.NORM),
    }
    for key, (folder, name, build, to_pose) in TORCH.items():
        net = build()
        blob = torch.load(folder / "models" / f"{name}_seed0.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(blob["state_dict"])
        net.eval()
        with torch.no_grad():
            inference = med_ms(lambda: to_pose(net, X0), 9)
        logs = json.loads((folder / "results" / f"{name}.json").read_text(encoding="utf-8"))["train_log"]
        R[key] = entry(float(np.mean([l["train_seconds"] for l in logs])), "CPU",
                       f"{len(logs)} 个种子的训练日志平均；每进程 {TRAIN_THREADS[key]} 线程",
                       inference=inference)
        print(f"{key} 训练 {R[key]['training_seconds']:.0f} s，推理 {inference:.2f} ms / 5000", flush=True)

    # ---- CDE-OpL ----
    cd = load_module("cde_run", EXP / "04_Xiang2026_cde_opl" / "run.py")
    geo = cd.kinematics_shim.nominal_geometry()

    def cde_train():
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        poses = P.sample_training_poses(cd.N_TRAIN, rng)
        Xtr = P.normalize_rods(P.forward_lengths(poses))
        Ytr = P.to_baseline_order(poses)
        C_, assign = cd.kmeans(Xtr, cd.K_CLUSTERS, seed=0)
        experts = [cd.ridge_fit(Xtr[assign == j], Ytr[assign == j] / cd.WNORM) for j in range(cd.K_CLUSTERS)]
        Yexp = np.empty((len(Xtr), 6))
        for j in range(cd.K_CLUSTERS):
            m_ = assign == j
            Yexp[m_] = (Xtr[m_] @ experts[j]) * cd.WNORM
        net = cd.DistillNet()
        opt = torch.optim.Adam(net.parameters(), lr=1e-3)
        Xt = torch.tensor(Xtr, dtype=torch.float32)
        Yt = torch.tensor(Yexp / cd.WNORM, dtype=torch.float32)
        g = torch.Generator().manual_seed(0)
        for _ in range(cd.DISTILL_ITERS):
            idx = torch.randint(0, len(Xt), (256,), generator=g)
            loss = ((net(Xt[idx]) - Yt[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        return net

    t0 = time.perf_counter()
    net = cde_train()
    cde_train_s = time.perf_counter() - t0

    def cde_infer():
        with torch.no_grad():
            coarse = net(X0).numpy() * cd.WNORM
        cd.se3_refine.refine_batch(geo, L0, coarse)

    R["cde_opl"] = entry(cde_train_s, "CPU", "聚类 + 蒸馏两阶段；含 LM 精化的完整推理",
                         inference=med_ms(cde_infer, 2))
    print(f"cde_opl 训练 {cde_train_s:.1f} s，推理 {R['cde_opl']['inference_ms']:.0f} ms / 5000", flush=True)

    # ---- Ours：残差适配 ----
    def pretrain():
        L, q0, dY, _ = PT.build_pretrain_set(n_machines=TRAIN_N_MACHINES, poses_per_machine=TRAIN_POSES_PER_MACHINE,
                                             scale=TRAIN_TOL_SCALE, seed=SEED)
        model_ = ResidualNet(seed=SEED)
        model_.fit(L, q0, dY, epochs=TRAIN_EPOCHS, batch=TRAIN_BATCH, lr=TRAIN_LR, seed=SEED,
                   patience=TRAIN_PATIENCE)
        return model_

    t0 = time.perf_counter()
    pretrain()
    pretrain_s = time.perf_counter() - t0
    solver = UncertaintySolver.load(MODEL_PATH)
    adapted, prep = [], []
    for i, m in enumerate(machines):
        s = UncertaintySolver(weights=base.W, residual=solver.residual.clone(), nominal_params=m["params"])
        t0 = time.perf_counter()
        s.adapt(m["pool"][P.ref_indices(i)], lam=EVAL_LAM, strategy=EVAL_STRATEGY)
        prep.append((time.perf_counter() - t0) * 1000.0)
        adapted.append(s)
    R["ours_residual"] = entry(pretrain_s, "CPU", "残差网公差预训练（20 台虚拟机构 × 600 位姿）",
                               prep=float(statistics.median(prep)),
                               inference=med_ms(lambda: adapted[0].predict(L0), 9))
    print(f"ours_residual 预训练 {pretrain_s:.1f} s，适配 {R['ours_residual']['prep_ms_per_machine']:.2f} ms/台，"
          f"推理 {R['ours_residual']['inference_ms']:.2f} ms / 5000", flush=True)

    # ---- Ours：几何标定 ----
    calib, cprep = [], []
    for i, m in enumerate(machines):
        ref = m["pool"][P.ref_indices(i)]
        c = CalibratedGeometrySolver(P.G.PRESET_V2, ref, P.G.forward_lengths(ref, m["geo"]))
        cprep.append(c.calib_seconds * 1000.0)
        calib.append(c)
    R["ours_calibration"] = entry(prep=float(statistics.median(cprep)),
                                  inference=med_ms(lambda: calib[0].predict(L0), 7))
    print(f"ours_calibration 标定 {R['ours_calibration']['prep_ms_per_machine']:.2f} ms/台，"
          f"推理 {R['ours_calibration']['inference_ms']:.2f} ms / 5000", flush=True)

    out = {"poses_per_batch": int(len(L0)), "torch_threads": int(torch.get_num_threads()),
           "elapsed_seconds": time.time() - t_all, "methods": R}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print("->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
