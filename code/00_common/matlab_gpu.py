#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""matlab_gpu.py — 00_common — 从 Python 调用 MATLAB 的 GPU 批量训练器（matlab/mlp_batch_train.m）。

为什么要有这一层：Python 里只有 CPU 版 PyTorch，本机现成的 GPU 环境是 MATLAB 的
（R2023b + 并行计算工具箱 + CUDA 前向兼容，名义网络就是在它上面训练的）。这里不安装任何东西。

做法：Python 把任务写成 .mat（三维数组，第三维是任务），把路径等参数写成 UTF-8 的 JSON，
再用 matlab -batch 跑一个 ASCII 路径的启动脚本；启动脚本读 JSON，再按 JSON 里的路径
（可以含中文）加载数据、训练、写结果。一次 MATLAB 会话内跑完全部任务。
"""
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.io as sio

HERE = Path(__file__).resolve().parent
MATLAB_EXE = Path(os.environ.get("MATLAB_EXE", "matlab"))
MATLAB_DIR = HERE / "matlab"
SCRATCH = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "zcode_mlpgpu"
CHUNK_TASKS = 1000          # 每批并行的任务数（实测：1000 个任务并行时每步约 33 ms）


def _stack(arrays, pad_width=None):
    """把一组 [n, d] 数码堆成 [n_max, d, T]，不足的行补零。返回 (数组, 每任务行数)。"""
    d = np.asarray(arrays[0]).shape[1]
    n = np.array([len(a) for a in arrays], dtype=float)
    nmax = int(n.max()) if pad_width is None else pad_width
    out = np.zeros((nmax, d, len(arrays)))
    for t, a in enumerate(arrays):
        a = np.asarray(a, dtype=float)
        out[:len(a), :, t] = a
    return out, n.reshape(1, -1)


def _stack_exact(arrays):
    """各行数相同的一组 [n, d] 数码堆成 [n, d, T]。"""
    a = np.asarray(arrays, dtype=float)
    return np.transpose(a, (1, 2, 0)), np.full((1, a.shape[0]), a.shape[1], dtype=float)


def _weights_pages(tasks):
    """tasks[t] = {"W": [in,out]×5, "b": [out]×5} -> (W0_k [in,out,T], b0_k [out,T])。"""
    out = {}
    for k in range(5):
        out[f"W0_{k + 1}"] = np.stack([t["W"][k] for t in tasks], axis=2)                    # [in,out,T]
        out[f"b0_{k + 1}"] = np.stack([np.asarray(t["b"][k], dtype=float) for t in tasks], axis=1)[None]   # [1,out,T]
    return out


def _run_matlab(job_name, job, scratch):
    data_path = scratch / f"{job_name}_data.mat"
    out_path = scratch / f"{job_name}_out.mat"
    json_path = scratch / f"{job_name}_job.json"
    launcher = scratch / f"{job_name}_run.m"
    sio.savemat(str(data_path), {k: np.asarray(v, dtype=float) for k, v in job.pop("arrays").items()})
    job = {**job, "data_file": str(data_path), "out_file": str(out_path)}
    json_path.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    launcher.write_text(
        f"job = jsondecode(fileread('{json_path}'));\n"
        f"addpath('{MATLAB_DIR}');\n"
        "mlp_batch_train(job);\n", encoding="utf-8")
    log = scratch / f"{job_name}_log.txt"
    with open(log, "wb") as f:
        r = subprocess.run([str(MATLAB_EXE), "-batch", f"run('{launcher}')"], cwd=str(scratch),
                           stdout=f, stderr=subprocess.STDOUT, timeout=3600)
    if r.returncode != 0 or not out_path.exists():
        raw = log.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("gbk", errors="replace")      # MATLAB 控制台是本地代码页
        raise RuntimeError(f"MATLAB 批量训练失败（退出码 {r.returncode}），日志末尾：\n{text[-1500:]}")
    return sio.loadmat(str(out_path))


def _info(res):
    """MATLAB 写回的 info 结构体 -> 扁平字典（标量取值，其余转列表）。"""
    s = res["info"][0, 0]
    out = {}
    for k in s.dtype.names:
        v = s[k]
        out[k] = str(np.asarray(v).ravel()[0]) if v.dtype.kind in "US" else np.asarray(v).ravel()[0]
    return out


def run_train(tasks, mode, device="gpu", linear_output=False, chunk=CHUNK_TASKS, name="job", extra=None, trainable=None):
    """并行训练一组任务并读回结果。

    tasks[t] = {
        "W": 5 个 [in,out] 权重，"b": 5 个 [out] 偏置，"lr": 学习率,
        "Xtr": [n,din]，"Ytr": [n,dout]，
        "Xva": [m,din]，"Yva": [m,dout]            （mode="cv"）
        "Xte": [N,din]，"steps": 步数              （mode="final"）
    }
    mode="cv"：按统一的 checkpoints 记录每个任务的验证均方误差，返回 (val_mse[T,K], info)。
    mode="final"：每个任务训练到自己的步数，返回该步的测试输出 (Yte[dout,N,T], info)。
    所有任务的验证集行数（cv）或测试集行数（final）必须相同。
    trainable：5 个 0/1，按层冻结（省略为全部更新）。
    """
    scratch = SCRATCH
    scratch.mkdir(parents=True, exist_ok=True)
    T = len(tasks)
    outs, infos = [], []
    for c0 in range(0, T, chunk):
        part = tasks[c0:c0 + chunk]
        arrays = _weights_pages(part)
        arrays["Xtr"], arrays["ntr"] = _stack([t["Xtr"] for t in part])
        arrays["Ytr"], _ = _stack([t["Ytr"] for t in part], pad_width=arrays["Xtr"].shape[0])
        arrays["lrs"] = np.array([[t["lr"] for t in part]]).T.reshape(1, -1)
        job = {"mode": mode, "device": device, "linear_output": bool(linear_output)}
        if trainable is not None:
            job["trainable"] = [int(bool(x)) for x in trainable]
        if mode == "cv":
            arrays["Xva"], arrays["nva"] = _stack([t["Xva"] for t in part])
            arrays["Yva"], _ = _stack([t["Yva"] for t in part], pad_width=arrays["Xva"].shape[0])
            arrays["checkpoints"] = np.asarray(extra["checkpoints"], dtype=float).reshape(1, -1)
        else:
            arrays["Xte"], _ = _stack_exact([t["Xte"] for t in part])
            arrays["steps"] = np.array([[t["steps"] for t in part]]).T.reshape(1, -1)
        job["arrays"] = arrays
        res = _run_matlab(f"{name}_{c0 // chunk:03d}", job, scratch)
        infos.append(_info(res))
        outs.append(res["val_mse"] if mode == "cv" else res["Yte"])
    if mode == "cv":
        return np.vstack(outs), infos
    return np.concatenate(outs, axis=2), infos
