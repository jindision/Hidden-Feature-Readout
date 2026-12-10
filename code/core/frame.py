#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""坐标口径转换：训练工程的内部坐标 <-> 使用方（总体）坐标。

内部坐标（core，训练工程与 04_算法 的约定）：
    R = Rx(RX) * Ry(RY) * Rz(-RZ)，Z 轴向下为正，平移在机体系。
使用方坐标（user，总体软件）：
    R = Rx(RX) * Ry(RY) * Rz(RZ)，Y 轴竖直向上，平移在机体系。

两者差一个固定变换：
    M = [[1,0,0],[0,0,-1],[0,-1,0]]
    (X,Y,Z)_user = M (X,Y,Z)_core = (X, -Z, -Y)
    R_user = M R_core M^T
角度不能逐分量照搬，必须按旋转矩阵变换后再分解。

与交付包 matlab/ui2nn.m、nn2ui.m 同一套公式（数值已逐位比对）。
位姿列序 [RX,RY,RZ,X,Y,Z]，角度 deg，平移 mm。
"""
import numpy as np

M = np.array([[1.0, 0.0, 0.0],
              [0.0, 0.0, -1.0],
              [0.0, -1.0, 0.0]])

_D2R = np.pi / 180.0
_R2D = 180.0 / np.pi


def _rot_xyz(rx, ry, rz):
    """批量 R = Rx(rx) * Ry(ry) * Rz(rz)，角度为度；返回 [N,3,3]。"""
    rx = np.asarray(rx, dtype=float) * _D2R
    ry = np.asarray(ry, dtype=float) * _D2R
    rz = np.asarray(rz, dtype=float) * _D2R
    c1, s1 = np.cos(rx), np.sin(rx)
    c2, s2 = np.cos(ry), np.sin(ry)
    c3, s3 = np.cos(rz), np.sin(rz)

    R = np.empty((rx.size, 3, 3))
    R[:, 0, 0] = c2 * c3
    R[:, 0, 1] = -c2 * s3
    R[:, 0, 2] = s2
    R[:, 1, 0] = s1 * s2 * c3 + c1 * s3
    R[:, 1, 1] = -s1 * s2 * s3 + c1 * c3
    R[:, 1, 2] = -s1 * c2
    R[:, 2, 0] = -c1 * s2 * c3 + s1 * s3
    R[:, 2, 1] = c1 * s2 * s3 + s1 * c3
    R[:, 2, 2] = c1 * c2
    return R


def _conj_m(R):
    """R2 = M R M^T（M 为符号置换矩阵）；R: [N,3,3]。"""
    R2 = np.empty_like(R)
    R2[:, 0, 0] = R[:, 0, 0]
    R2[:, 0, 1] = -R[:, 0, 2]
    R2[:, 0, 2] = -R[:, 0, 1]
    R2[:, 1, 0] = -R[:, 2, 0]
    R2[:, 1, 1] = R[:, 2, 2]
    R2[:, 1, 2] = R[:, 2, 1]
    R2[:, 2, 0] = -R[:, 1, 0]
    R2[:, 2, 1] = R[:, 1, 2]
    R2[:, 2, 2] = R[:, 1, 1]
    return R2


def _angles_user(R):
    """R = Rx*Ry*Rz 的角度分解（度）。"""
    ry = np.arcsin(np.clip(R[:, 0, 2], -1.0, 1.0))
    rx = np.arctan2(-R[:, 1, 2], R[:, 2, 2])
    rz = np.arctan2(-R[:, 0, 1], R[:, 0, 0])
    return np.column_stack([rx, ry, rz]) * _R2D


def _angles_core(R):
    """R = Rx*Ry*Rz(-RZ) 的角度分解（度），返回 [RX,RY,RZ]。"""
    ry = np.arcsin(np.clip(R[:, 0, 2], -1.0, 1.0))
    rx = np.arctan2(-R[:, 1, 2], R[:, 2, 2])
    rz = np.arctan2(R[:, 0, 1], R[:, 0, 0])
    return np.column_stack([rx, ry, rz]) * _R2D


def _vec_m(V):
    """(X,Y,Z) -> (X,-Z,-Y)；M 是对合，正反同式。"""
    V = np.asarray(V, dtype=float)
    return np.column_stack([V[:, 0], -V[:, 2], -V[:, 1]])


def to_user(P):
    """内部坐标位姿 [N,6] -> 使用方坐标位姿 [N,6]。"""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    R = _rot_xyz(P[:, 0], P[:, 1], -P[:, 2])
    ang = _angles_user(_conj_m(R))
    return np.hstack([ang, _vec_m(P[:, 3:6])])


def to_core(P):
    """使用方坐标位姿 [N,6] -> 内部坐标位姿 [N,6]。"""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    R = _rot_xyz(P[:, 0], P[:, 1], P[:, 2])
    ang = _angles_core(_conj_m(R))
    return np.hstack([ang, _vec_m(P[:, 3:6])])


def rotmats_core(P):
    """内部坐标位姿 -> 旋转矩阵 [N,3,3]（R = Rx*Ry*Rz(-RZ)）。"""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    return _rot_xyz(P[:, 0], P[:, 1], -P[:, 2])


def rotmats_user(P):
    """使用方坐标位姿 -> 旋转矩阵 [N,3,3]（R = Rx*Ry*Rz）。"""
    P = np.atleast_2d(np.asarray(P, dtype=float))
    return _rot_xyz(P[:, 0], P[:, 1], P[:, 2])


def geodesic_deg(P_true, P_pred, frame="core"):
    """测地线角误差（度）：两个旋转矩阵夹角的 arccos。坐标口径无关。"""
    if frame == "user":
        Ra, Rb = rotmats_user(P_true), rotmats_user(P_pred)
    else:
        Ra, Rb = rotmats_core(P_true), rotmats_core(P_pred)
    # trace(Ra^T Rb) = sum(Ra * Rb)
    tr = np.sum(Ra * Rb, axis=(1, 2))
    c = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    return np.arccos(c) * _R2D


if __name__ == "__main__":
    # 王婉怡的实测行：UI 位姿 -> 内部坐标的期望值（与 MATLAB ui2nn 一致）
    ui = np.array([[-0.051054, 2.6933, 4.8647, 21.501, 13.4264, 26.594]])
    exp = np.array([[-0.178086, 4.859313, -2.703023, 21.501, -26.594, -13.4264]])
    got = to_core(ui)
    print("to_core :", np.round(got, 6))
    print("expected:", exp)
    print("max|diff|", np.max(np.abs(got - exp)))

    rng = np.random.default_rng(7)
    n = 2000
    lo = [-13.86, -13.22, -17.86, -62.54, -65.38, -54.11]
    hi = [13.86, 16.59, 17.86, 60.93, 65.38, 54.07]
    X = rng.uniform(lo, hi, size=(n, 6))
    Y = to_core(to_user(X))
    print("roundtrip max:", np.max(np.abs(Y - X)))
    assert np.max(np.abs(got - exp)) < 1e-5
    assert np.max(np.abs(Y - X)) < 1e-9
    print("PASS")