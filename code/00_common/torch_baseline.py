#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""00_common/torch_baseline.py — torch 基线共用的训练配方与评估协议。

GraphConvTransformer / RNSA-EC / DQNN-ARMA 都是"归一化杆长 -> 位姿"的单帧回归器，三者用同一套配方。
各子文件夹只提供三样东西：
    build_net()   建网络
    loss_fn()     训练/验证损失，签名 (net_out, target_norm) -> 标量
    to_pose()     net_out -> [N,6] 基线列序 [X,Y,Z,RX,RY,RZ]（mm, deg）

配方
  数据   名义几何工作空间内均匀采样，按种子互不相交：训练 N_TRAIN 个、验证 N_VAL 个
  输入   归一化杆长 [0,1]（protocol.normalize_rods）
  目标   归一化位姿 = 位姿 / NORM（基线列序）。与 04_算法 的名义网络一样，输入输出都归一化
  优化   Adam lr 1e-3，warmup 50 步，余弦衰减到 1e-5，batch 256，固定跑满 MAX_STEPS 步
  选权重 每 VAL_EVERY 步算一次验证损失，全程取验证损失最低的那份（不早停：学习率高的阶段验证损失
         上下抖动，按"连续几次不降"早停会过早停在一个差的地方；跑满预算对没触发过早停的模型完全等价）
  评估   protocol.evaluate（10 台扰动机构 × 5000 位姿）；
         另在 protocol.fit_set 上报"名义结构拟合误差"——各方法自己那张考卷的成绩

用法（在 对比实验/ 下）
    python 05_GraphConv2024/train.py [seed ...]    训练，默认 3 个种子；已有 checkpoint 的种子跳过
    python 05_GraphConv2024/run.py                 评估，写 results/*.json
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import protocol as P  # noqa: E402

SEEDS = (0, 1, 2)
N_TRAIN, N_VAL = 200_000, 20_000
BATCH = 256
LR, LR_MIN, WARMUP = 1e-3, 1e-5, 50
MAX_STEPS, VAL_EVERY = 100_000, 2_000
# 各轴工作空间半幅，基线列序 [X,Y,Z,RX,RY,RZ]（mm, mm, mm, deg, deg, deg）
NORM = torch.tensor([65.378125, 65.378125, 54.10625, 13.86070313, 16.59199219, 17.86289062],
                    dtype=torch.float32)

RECIPE = {
    "n_train": N_TRAIN, "n_val": N_VAL, "batch": BATCH,
    "lr": LR, "lr_min": LR_MIN, "warmup_steps": WARMUP, "schedule": "cosine",
    "max_steps": MAX_STEPS, "val_every": VAL_EVERY,
    "checkpoint": "跑满 max_steps，取验证损失最低的权重（不早停）",
    "targets": "归一化位姿（位姿/NORM）", "optimizer": "Adam", "n_fit": P.N_FIT,
}


def normalized_mse(pred, target_norm):
    """归一化 MSE：网络输出与目标都在归一化单位下。"""
    return torch.mean((pred - target_norm) ** 2)


def build_dataset(seed):
    """训练集 + 验证集。同一种子可复现。返回 (Xtr, Ytr, Xva, Yva)，目标为归一化位姿。"""
    rng = np.random.default_rng(seed)

    def part(n):
        poses = P.sample_training_poses(n, rng)
        return (torch.tensor(P.normalize_rods(P.forward_lengths(poses)), dtype=torch.float32),
                torch.tensor(P.to_baseline_order(poses) / NORM.numpy(), dtype=torch.float32))

    Xtr, Ytr = part(N_TRAIN)
    Xva, Yva = part(N_VAL)
    return Xtr, Ytr, Xva, Yva


def nominal_fit(predict):
    """名义结构拟合误差（题目见 protocol.fit_set）。predict(X_norm[N,6]) -> Tensor[N,6] 基线列序位姿。"""
    def call(L):
        with torch.no_grad():
            out = torch.cat([predict(torch.tensor(L[i:i + 4096])) for i in range(0, len(L), 4096)])
            return P.from_baseline_order(out.numpy())

    return P.nominal_fit(call)


def lr_factor(step):
    """LambdaLR 用：warmup 线性升到 LR，再余弦降到 LR_MIN。"""
    if step < WARMUP:
        return (step + 1) / WARMUP
    p = min(1.0, (step - WARMUP) / max(1, MAX_STEPS - WARMUP))
    return (LR_MIN + (LR - LR_MIN) * 0.5 * (1 + math.cos(math.pi * p))) / LR


def validation_loss(net, loss_fn, X, Y):
    net.eval()
    total = 0.0
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb, yb = X[i:i + 4096], Y[i:i + 4096]
            total += float(loss_fn(net(xb), yb)) * len(xb)
    net.train()
    return total / len(X)


def train_one(name, build_net, loss_fn, seed):
    """训练一个种子，返回 (state_dict, log)。不写文件。"""
    t0 = time.time()
    torch.manual_seed(seed)
    net = build_net()
    Xtr, Ytr, Xva, Yva = build_dataset(seed)
    n = len(Xtr)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    best, best_step, best_state, step, epoch = float("inf"), 0, None, 0, 0
    curve, run = [], []
    while step < MAX_STEPS:
        perm = torch.from_numpy(np.random.default_rng(seed + 10000 + epoch).permutation(n))
        for s in range(0, n, BATCH):
            idx = perm[s:s + BATCH]
            loss = loss_fn(net(Xtr[idx]), Ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            step += 1
            run.append(float(loss.detach()))
            if step % VAL_EVERY == 0:
                vl = validation_loss(net, loss_fn, Xva, Yva)
                curve.append({"step": step, "train_loss": float(np.mean(run)), "val_loss": vl,
                              "lr": sched.get_last_lr()[0]})
                run = []
                if vl < best:
                    best, best_step = vl, step
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                print(f"  [{name} seed {seed}] step {step:>6}/{MAX_STEPS}  "
                      f"val {vl:.3e} (best {best:.3e} @ {best_step})  {time.time() - t0:.0f}s", flush=True)
            if step >= MAX_STEPS:
                break
        epoch += 1
    log = {"seed": seed, "steps_run": step,
           "best_step": best_step, "best_val_loss": best, "final_lr": curve[-1]["lr"],
           "n_params": int(sum(p.numel() for p in net.parameters())),
           "train_seconds": time.time() - t0, "val_curve": curve}
    return best_state, log


def seeds_from_argv(argv=None):
    """命令行里的种子列表；没给就用 SEEDS。"""
    argv = sys.argv[1:] if argv is None else argv
    return tuple(int(a) for a in argv) if argv else SEEDS


def train_seeds(name, build_net, loss_fn, model_dir, seeds=SEEDS):
    """逐个种子训练并保存 models/{name}_seed{s}.pt（含训练日志）。已有 checkpoint 的种子跳过。"""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        ck = model_dir / f"{name}_seed{seed}.pt"
        if ck.exists():
            print(f"[{name} seed {seed}] 已有 {ck.name}，跳过（要重训请先删除它）", flush=True)
            continue
        state, log = train_one(name, build_net, loss_fn, seed)
        torch.save({"state_dict": state, "train_log": log, "recipe": RECIPE}, ck)
        print(f"[{name} seed {seed}] 完成：{log['steps_run']} 步，"
              f"最优验证损失 {log['best_val_loss']:.3e} @ {log['best_step']}，"
              f"{log['train_seconds']:.0f}s -> {ck.name}", flush=True)


def evaluate_torch(name, build_net, to_pose, source, model_dir, notes=""):
    """加载 3 个种子的 checkpoint，统一协议评估 + 名义拟合，返回汇总 dict（不写文件）。"""
    model_dir = Path(model_dir)
    t0 = time.time()
    results, fits, logs = [], [], []
    for seed in SEEDS:
        ck = model_dir / f"{name}_seed{seed}.pt"
        if not ck.exists():
            raise FileNotFoundError(f"缺少 checkpoint {ck}，先跑对应子文件夹的 train.py")
        blob = torch.load(ck, map_location="cpu", weights_only=True)
        net = build_net()
        net.load_state_dict(blob["state_dict"])
        net.eval()
        logs.append(blob["train_log"])

        def predict(X, _net=net):
            with torch.no_grad():
                return torch.cat([to_pose(_net(X[i:i + 4096])) for i in range(0, len(X), 4096)])

        def predict_poses(L):
            return P.from_baseline_order(
                predict(torch.tensor(P.normalize_rods(L), dtype=torch.float32)).numpy())

        r = P.evaluate(name, predict_poses, source=source, notes=notes or f"seed {seed}")
        results.append(r)
        fits.append(nominal_fit(lambda X, _p=predict: _p(X)))
        print(f"[{name} seed {seed}] 失配 err_index={r['pooled']['err_index_mean']:.4f}  "
              f"名义拟合 err_index={fits[-1]['err_index_mean']:.4f}", flush=True)

    keys = ("e_theta_mean", "e_theta_p95", "e_t_mean", "e_t_p95", "err_index_mean", "err_index_p95")
    pooled = {k: float(np.mean([r["pooled"][k] for r in results])) for k in keys}
    return {
        "method": name, "source": source, "notes": notes, "protocol": P.PROTOCOL,
        "recipe": RECIPE,
        "n_poses_total": results[0]["n_poses_total"], "pooled": pooled,
        "nominal_fit": {k: float(np.mean([s[k] for s in fits])) for k in keys},
        "per_seed": [{"seed": s, "pooled": r["pooled"], "nominal_fit": ft}
                     for s, r, ft in zip(SEEDS, results, fits)],
        "per_machine_seed0": results[0]["per_machine"],
        "train_log": [{"seed": l["seed"], "steps_run": l["steps_run"],
                       "best_step": l["best_step"], "best_val_loss": l["best_val_loss"],
                       "n_params": l["n_params"], "train_seconds": l["train_seconds"],
                       "val_curve": l["val_curve"]} for l in logs],
        "elapsed_seconds": time.time() - t0,
    }


def write_results(path, out):
    """写 results JSON（NaN 直接报错，不写进文件）。"""
    import json
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
