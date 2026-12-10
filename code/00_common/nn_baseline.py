#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""nn_baseline.py — 00_common — 以名义网络 G 为初始化的神经网络补偿方法：统一流程（MATLAB GPU 批量训练）。

规则一（所有方法以 G 为起点）在这里的体现：
  finetune_all    迁移网络：G 的全部权重作初值，在参考测量上全量微调（Xu 等 2024；Tian 等 2025）。
  finetune_last   迁移网络的变体：只微调输出层（迁移学习的常见做法）。
  deviation       位姿偏差网络：输入 = [归一化杆长, G 的归一化输出]，隐层取 G 的权重（新增的 6 个输入权重置零），
                  输出层置零（初始偏差为 0），输出偏差；位姿 = G(L) + 偏差
                  （Zhu 等 2024、2025 的“预测偏差再补偿”思想，按规则一以 G 为起点）。

学习率与步数不手定：在每台机器的参考测量上做 5 折交叉验证，候选里包含“步数 0”（即保持 G 不动），
取验证误差最小者（并列时取步数小、学习率小者）。全部训练在 MATLAB GPU 上按页并行完成；
交叉验证与最终训练的墙钟时间都计入该方法自己的训练时间（规则二）。
"""
import sys
import os
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import compensation as C  # noqa: E402
import matlab_gpu as MG  # noqa: E402

LRS = (1e-4, 1e-3, 1e-2)
CHECKPOINTS = (0, 5, 10, 20, 50, 100, 200, 400)
FOLDS = 5
VARIANTS = {
    "finetune_all": dict(linear=False, trainable=[1, 1, 1, 1, 1], label="迁移网络（全量微调）"),
    "finetune_last": dict(linear=False, trainable=[0, 0, 0, 0, 1], label="迁移网络（只微调输出层）"),
    "deviation": dict(linear=True, trainable=[1, 1, 1, 1, 1], label="位姿偏差网络（以 G 为起点）"),
}


def net_input(L, variant):
    X = C.norm_input(L)
    if variant == "deviation":
        X = np.hstack([X, C.to_norm_target(C.g_predict(L))])
    return X


def init_net(variant):
    Ws, bs = C.g_layers()
    if variant == "deviation":
        Ws, bs = list(Ws), list(bs)
        Ws[0] = np.vstack([Ws[0], np.zeros_like(Ws[0])])
        Ws[-1], bs[-1] = np.zeros_like(Ws[-1]), np.zeros_like(bs[-1])
    return Ws, bs


def n_parameters(variant):
    Ws, bs = init_net(variant)
    return int(sum(w.size for w in Ws) + sum(b.size for b in bs))


def n_updated(variant):
    Ws, bs = init_net(variant)
    tr = VARIANTS[variant]["trainable"]
    return int(sum(w.size * t for w, t in zip(Ws, tr)) + sum(b.size * t for b, t in zip(bs, tr)))


def _target(inp, variant):
    if variant == "deviation":
        return C.to_norm_target(inp["ref_poses"]) - C.to_norm_target(C.g_predict(inp["ref_lengths"]))
    return C.to_norm_target(inp["ref_poses"])


def _forward(X, Ws, bs, linear):
    for k in range(5):
        X = X @ Ws[k] + bs[k]
        if k < 4 or not linear:
            X = np.tanh(X)
    return X


def _allocate(infos, cfg_of_task, n_cfg):
    """把各次 MATLAB 调用的训练时间按任务数分摊到各配置，返回每个配置合计的秒数。"""
    out, off = np.zeros(n_cfg), 0
    for info in infos:
        n, seconds = int(info["n_tasks"]), float(info["train_seconds"])
        out += np.bincount(cfg_of_task[off:off + n], minlength=n_cfg) / n * seconds
        off += n
    return out


def _run_group(cfgs, variant, name, inputs=None):
    """一组配置一起跑：交叉验证选参 -> 最终训练 -> 每台机器的预测位姿、训练时间、选择结果。
    inputs 给定时用它（键为配置元组，值为 machine_inputs 形状的列表），否则按配置自己取。"""
    spec = VARIANTS[variant]
    Ws, bs = init_net(variant)
    if inputs is None:
        inputs = {c: C.machine_inputs(*c[:5]) for c in cfgs}
    flat = [(ci, inp) for ci, c in enumerate(cfgs) for inp in inputs[c]]      # (配置序号, 机器输入)
    cfg_of_cm = np.array([ci for ci, _ in flat])
    n_cm, L, K = len(flat), len(LRS), len(CHECKPOINTS)

    cv_tasks = []
    for _, inp in flat:
        X, Y = net_input(inp["ref_lengths"], variant), _target(inp, variant)
        for lr in LRS:
            for f in range(FOLDS):
                va = np.arange(f, len(X), FOLDS)
                tr = np.setdiff1d(np.arange(len(X)), va)
                cv_tasks.append({"W": Ws, "b": bs, "lr": lr, "Xtr": X[tr], "Ytr": Y[tr], "Xva": X[va], "Yva": Y[va]})
    val, cv_infos = MG.run_train(cv_tasks, "cv", linear_output=spec["linear"], trainable=spec["trainable"],
                                 extra={"checkpoints": CHECKPOINTS}, name=f"{name}_cv")
    val = val.reshape(n_cm, L, FOLDS, K).mean(axis=2)                        # [机器, 学习率, 检查步]
    best = val.transpose(0, 2, 1).reshape(n_cm, K * L).argmin(axis=1)        # 并列时取步数小、学习率小者
    ck_idx, lr_idx = best // L, best % L

    final_tasks, final_of, cfg_of_final = [], {}, []
    for k, (ci, inp) in enumerate(flat):
        s = CHECKPOINTS[ck_idx[k]]
        if s:
            final_of[k], cfg_of_final = len(final_tasks), cfg_of_final + [ci]
            final_tasks.append({"W": Ws, "b": bs, "lr": LRS[lr_idx[k]], "steps": s,
                                "Xtr": net_input(inp["ref_lengths"], variant), "Ytr": _target(inp, variant),
                                "Xte": net_input(inp["L_test"], variant)})
    Yte, fin_infos = None, []
    if final_tasks:
        Yte, fin_infos = MG.run_train(final_tasks, "final", linear_output=spec["linear"], trainable=spec["trainable"],
                                      name=f"{name}_final")

    t_cv = _allocate(cv_infos, np.repeat(cfg_of_cm, L * FOLDS), len(cfgs))
    t_fin = _allocate(fin_infos, np.array(cfg_of_final, dtype=int), len(cfgs)) if final_tasks else np.zeros(len(cfgs))
    half = C.nominal_weights()["opt_span"] / 2.0

    results, predict_seconds = {}, {}
    for ci, c in enumerate(cfgs):
        preds, fit_s, sel = [], [], []
        ks = np.where(cfg_of_cm == ci)[0]
        for k in ks:
            inp, s = flat[k][1], CHECKPOINTS[ck_idx[k]]
            base = C.g_predict(inp["L_test"])
            if s:
                y = Yte[:, :, final_of[k]]
                preds.append(base + y * half if spec["linear"] else C.from_norm_target(y))
            else:
                preds.append(base)
            fit_s.append((t_cv[ci] + t_fin[ci]) / len(ks))
            sel.append({"selected_lr": LRS[lr_idx[k]], "selected_steps": int(s), "updated": bool(s),
                        "cv_mse_keep": float(val[k, :, 0].min()), "cv_mse_selected": float(val[k, lr_idx[k], ck_idx[k]])})
        # 推理计时：与该变体同结构的 numpy 前向（float64），只用于报告耗时
        Xte = net_input(flat[ks[0]][1]["L_test"], variant)
        t0 = time.perf_counter()
        _forward(Xte, Ws, bs, spec["linear"])
        predict_seconds[c] = [1000.0 * (time.perf_counter() - t0)] * len(ks)
        results[c] = {"inputs": inputs[c], "preds": preds, "fit_seconds": fit_s, "selection": sel,
                      "train_seconds": float(t_cv[ci] + t_fin[ci])}
    device_info = {"device": str(cv_infos[0]["device"]), "gpu_name": str(cv_infos[0]["gpu_name"])}
    return results, device_info


def run(method_dir, filename, variant, family, source, g_role, notes, cfgs=None, label=None):
    """跑完一套配置并写 results/<filename>.json。主结果配置单独跑，使它的训练时间不含其他配置的分摊。"""
    cfgs = list(C.suite_configs() if cfgs is None else cfgs)
    groups = []
    if C.MAIN_CONFIG in cfgs:
        groups.append(([C.MAIN_CONFIG], "main"))
        cfgs = [c for c in cfgs if c != C.MAIN_CONFIG]
    if cfgs:
        groups.append((cfgs, "rest"))
    all_cfg = [c for g, _ in groups for c in g]
    inputs_all = {}
    results, train_s, infos = {}, {}, []
    for g, tag in groups:
        res, info = _run_group(g, variant, f"{variant}_{tag}")
        infos.append(info)
        results.update(res)
        for c in g:
            inputs_all[c] = res[c]["inputs"]
    runs = []
    for c in all_cfg:
        r = results[c]
        rec = C.run_record(c)
        dump = f"{filename}__{rec['config']}" if os.environ.get("REGION_DUMP") == "1" else None
        run = C.score_run(inputs_all[c], r["preds"], r["fit_seconds"], predict_seconds=None, dump=dump)
        for row, sel in zip(run["per_machine"], r["selection"]):
            row.update(sel)
        run.update(rec)
        run["train_seconds"] = r["train_seconds"]
        run["within_budget"] = C.within_budget(r["train_seconds"])
        runs.append(run)
    doc = {"method": filename, "label": label or VARIANTS[variant]["label"], "family": family, "variant": variant,
           "source": source, "g_role": g_role, "notes": notes,
           "parameters": {"total": n_parameters(variant), "updated": n_updated(variant)},
           "training": {"device": infos[0]["device"], "gpu": infos[0]["gpu_name"],
                        "grid": {"learning_rates": list(LRS), "checkpoints": list(CHECKPOINTS), "folds": FOLDS},
                        "budget_total_seconds": C.BUDGET_TOTAL_S},
           "runs": runs}
    path = C.save(method_dir, filename, doc)
    print(f"-> {path}")
    for run in runs:
        print(f"  {run['config']:<42} err_index={run['pooled']['err_index_mean']:.6f}  训练 {run['train_seconds']:.2f}s"
              f"{'（超预算）' if not run['within_budget'] else ''}  更新 {sum(r['updated'] for r in run['per_machine'])}/10")
    return doc
