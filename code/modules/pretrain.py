#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""公差预训练——历史编号 M2（陈张天方案 p:92-99）。

用多个虚拟机构（每个机构一组固定几何参数，参数在公差内扰动）生成训练集，
让补偿网络先接触"可能出现的误差形态"。这是残差补偿网络的训练方式，不是独立计算单元。

有效维度处理（方案 p:45 的谨慎 + paramSensitivity 实测）：
  - 固定 H_iron（与 Lower2bt 只以和的形式进入几何，完全等价，不可单独辨识）
  - 其余 10 个参数按 ±scale 相对扰动
"""
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core import geometry as G  # noqa: E402
from core import net as N  # noqa: E402
from modules.residual import ResidualNet  # noqa: E402


def build_pretrain_set(n_machines=20, poses_per_machine=600, scale=0.01, seed=0):
    """返回 (L, q0, dY, metas)：三件套均为 [N,6]，meta 记录每个机构的参数比例。"""
    W = _load_weights()
    Ls, Qs, Ds, metas = [], [], [], []
    for j in range(n_machines):
        mp = G.make_machine(np.random.default_rng(seed + 700 + j), scale)
        gj = G.build_geometry(mp)
        # 缩小拒绝采样的临时数组，保留同一随机序列及最多 1600 万个候选位姿的预算。
        P = G.sample_valid_poses(gj, poses_per_machine, np.random.default_rng(seed + 2000 + j),
                                 chunk=20_000, max_round=800)
        L = G.forward_lengths(P, gj)
        q0 = N.forward(L, W)
        Ls.append(L)
        Qs.append(q0)
        Ds.append(P - q0)
        metas.append({"machine": j,
                      "ratio": {k: (mp[k] / G.PRESET_V2[k] if abs(G.PRESET_V2[k]) > 1e-9 else None)
                                for k in G.PERTURB_KEYS}})
    return np.vstack(Ls), np.vstack(Qs), np.vstack(Ds), metas


def pretrain(n_machines=20, poses_per_machine=600, scale=0.01, seed=0,
             epochs=300, lr=2e-3):
    """在多个虚拟机构上预训练 M1，返回 (model, hist)。"""
    L, q0, dY, metas = build_pretrain_set(n_machines, poses_per_machine, scale, seed)
    model = ResidualNet(seed=seed)
    hist = model.fit(L, q0, dY, epochs=epochs, lr=lr, seed=seed)
    hist.update({"n_samples": int(len(L)), "n_machines": n_machines,
                 "poses_per_machine": poses_per_machine, "scale": scale})
    return model, hist


_WEIGHTS = None


def _load_weights():
    global _WEIGHTS
    if _WEIGHTS is None:
        _WEIGHTS = N.load_weights_txt(N.find_weights(_ROOT))
    return _WEIGHTS


if __name__ == "__main__":
    import time
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    m, h = pretrain()
    print(f"预训练完成: {h['n_samples']} 样本，最优 epoch {h['best_epoch']}，"
          f"用时 {time.time()-t0:.1f}s")
