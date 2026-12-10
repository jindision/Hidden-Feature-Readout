#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""小型 MLP（numpy 手写 Adam）—— 本机无 torch。

实现思想源自 2026-11-15 转台参数不确定性方案的诊断模块（历史溯源，原文件已并入本库）。
"""
import copy

import numpy as np


class MLP:
    def __init__(self, sizes, rng):
        self.sizes = list(sizes)
        self.W, self.b = [], []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            self.W.append(rng.normal(0.0, np.sqrt(2.0 / (a + b)), (a, b)))
            self.b.append(np.zeros(b))

    def forward(self, x):
        a = x
        for i in range(len(self.W)):
            a = a @ self.W[i] + self.b[i]
            if i < len(self.W) - 1:
                a = np.tanh(a)
        return a

    def features(self, x):
        a = x
        for i in range(len(self.W) - 1):
            a = np.tanh(a @ self.W[i] + self.b[i])
        return a

    def fit(self, X, Y, Xv, Yv, epochs=300, batch=512, lr=2e-3, seed=0, patience=40):
        rng = np.random.default_rng(seed)
        params = self.W + self.b
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        best = (np.inf, None, 0)
        bad = 0
        n = len(X)
        for ep in range(epochs):
            order = rng.permutation(n)
            for s in range(0, n, batch):
                idx = order[s:s + batch]
                xb, yb = X[idx], Y[idx]
                acts = [xb]
                a = xb
                for i in range(len(self.W)):
                    a = a @ self.W[i] + self.b[i]
                    if i < len(self.W) - 1:
                        a = np.tanh(a)
                        acts.append(a)
                    else:
                        out = a
                g = (out - yb) * (2.0 / len(idx))
                gW, gb = [None] * len(self.W), [None] * len(self.W)
                for i in range(len(self.W) - 1, -1, -1):
                    gW[i] = acts[i].T @ g
                    gb[i] = g.sum(axis=0)
                    if i > 0:
                        g = (g @ self.W[i].T) * (1.0 - acts[i] ** 2)
                grads = gW + gb
                t += 1
                for j, (p, gr) in enumerate(zip(params, grads)):
                    m[j] = b1 * m[j] + (1 - b1) * gr
                    v[j] = b2 * v[j] + (1 - b2) * gr * gr
                    mh = m[j] / (1 - b1 ** t)
                    vh = v[j] / (1 - b2 ** t)
                    p -= lr * mh / (np.sqrt(vh) + eps)
            vl = float(np.mean((self.forward(Xv) - Yv) ** 2))
            if vl < best[0] - 1e-10:
                best = (vl, [p.copy() for p in params], ep)
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        for p, bp in zip(params, best[1]):
            p[...] = bp
        return {"best_val_mse": best[0], "best_epoch": best[2], "epochs_run": ep + 1}

    def adapt_output_layer(self, X, Y, lam=1e-3):
        """冻结隐层，岭回归重拟合输出层。"""
        H = self.features(X)
        H1 = np.hstack([H, np.ones((len(H), 1))])
        A = H1.T @ H1 + lam * np.eye(H1.shape[1])
        sol = np.linalg.solve(A, H1.T @ Y)
        self.W[-1] = sol[:-1]
        self.b[-1] = sol[-1]
        return self

    def clone(self):
        return copy.deepcopy(self)

    def predict(self, X):
        return self.forward(X)
