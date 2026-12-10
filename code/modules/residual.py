#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""残差补偿网络（12→32→32→6）——历史编号 M1。

输入 [六杆长 L, 名义网络输出 q0]，输出修正量 Δ（前三维旋转向量，后三维全局平移差）。
包含输入/输出标准化常量与权重存取，保证 fit / adapt / predict 三者口径一致。

原网络（交付包 6-32-64-64-32-6）权重与本模块无关、且不被修改。
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.mlp import MLP  # noqa: E402

SIZES = [12, 32, 32, 6]


class ResidualNet:
    def __init__(self, seed=0):
        self.mlp = MLP(SIZES, np.random.default_rng(seed))
        self.xm = self.xs = self.ym = self.ys = None

    # ---------- 特征 ----------
    @staticmethod
    def features(L, q0):
        return np.hstack([np.atleast_2d(L), np.atleast_2d(q0)])

    def _nx(self, X):
        return (X - self.xm) / self.xs

    # ---------- 训练 ----------
    def fit(self, L, q0, dY, epochs=300, batch=512, lr=2e-3, seed=0, patience=40):
        X = self.features(L, q0)
        Y = np.atleast_2d(dY)
        self.xm, self.xs = X.mean(0), X.std(0) + 1e-9
        self.ym, self.ys = Y.mean(0), Y.std(0) + 1e-9
        Xn = self._nx(X)
        Yn = (Y - self.ym) / self.ys
        rng = np.random.default_rng(seed + 1)
        perm = rng.permutation(len(Xn))
        cut = int(len(Xn) * 0.85)
        tr, va = perm[:cut], perm[cut:]
        return self.mlp.fit(Xn[tr], Yn[tr], Xn[va], Yn[va],
                            epochs=epochs, batch=batch, lr=lr,
                            seed=seed, patience=patience)

    # ---------- 单机适配（M3 调用） ----------
    def adapt(self, L_ref, q0_ref, dY_ref, lam=0.03):
        """冻结两隐层，岭回归重拟合输出层（198 参数）。"""
        X = self._nx(self.features(L_ref, q0_ref))
        Y = (np.atleast_2d(dY_ref) - self.ym) / self.ys
        self.mlp.adapt_output_layer(X, Y, lam=lam)
        return self

    # ---------- 推理 ----------
    def predict_delta(self, L, q0):
        X = self._nx(self.features(L, q0))
        return self.mlp.predict(X) * self.ys + self.ym

    # ---------- 存取 ----------
    def save(self, path, meta=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        d = {"xm": self.xm, "xs": self.xs, "ym": self.ym, "ys": self.ys,
             "n_layers": len(self.mlp.W)}
        for i, (W, b) in enumerate(zip(self.mlp.W, self.mlp.b), start=1):
            d[f"W{i}"] = W
            d[f"b{i}"] = b
        np.savez(path, **d)
        if meta is not None:
            with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
        return path

    @classmethod
    def load(cls, path):
        z = np.load(path)
        obj = cls.__new__(cls)
        obj.mlp = MLP(SIZES, np.random.default_rng(0))
        n = int(z["n_layers"])
        obj.mlp.W = [z[f"W{i}"] for i in range(1, n + 1)]
        obj.mlp.b = [z[f"b{i}"] for i in range(1, n + 1)]
        obj.xm, obj.xs = z["xm"], z["xs"]
        obj.ym, obj.ys = z["ym"], z["ys"]
        return obj

    def clone(self):
        return copy.deepcopy(self)
