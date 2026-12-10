#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""转台几何模型：位姿 -> 六杆长（解析逆解）。

解析式逐行移植自训练工程 netConfig.m（buildGeometry）与
calresLengthBatch.m（历史溯源；本包为独立实现，不引用原工程）。

位姿列序: [RX, RY, RZ, X, Y, Z]  单位 deg,deg,deg,mm,mm,mm
杆长单位 mm
"""
import numpy as np

# 测试基准 v2 机型的 11 个结构参数（来源：训练工程 turntablePresets.m:22-25，历史溯源）
PRESET_V2 = {
    "R": 710.1, "r": 225.4, "D": 180.0, "d": 135.0,
    "Upper2gd": 748.6, "Upper_Radis": 217.0,
    "Lower2bt": 64.5, "Upper2ht": 70.5, "H_iron": 0.0,
    "Cen_X": 0.0, "Cen_Y": 0.0,
}

# 杆长合格区间（turntablePresets.m:26）与位姿范围（:29-31）
IPT_BOUND = np.array([[860.0] * 6, [779.0] * 6])
OPT_BOUND = np.array([
    [13.86070313, 16.59199219, 17.86289062, 60.934375, 65.378125, 54.0703125],
    [-13.86070313, -13.22332031, -17.86289062, -62.540625, -65.378125, -54.10625],
])


def _cosd(x):
    return np.cos(np.deg2rad(x))


def _sind(x):
    return np.sin(np.deg2rad(x))


def relink(p):
    """派生量：Base_H / Center_H / UpperJ_Radis（netConfig.m:81-84）。"""
    q = dict(p)
    q["Base_H"] = p["Lower2bt"] + p["H_iron"]
    q["Center_H"] = p["Upper2gd"] + p["Upper_Radis"]
    q["UpperJ_Radis"] = p["Upper_Radis"] + p["Upper2ht"]
    return q


def build_geometry(p):
    """9+2 个结构参数 -> 5 个预计算量（netConfig.m:128 buildGeometry）。"""
    q = relink(p)

    a_theta = np.rad2deg(np.arcsin(q["d"] / (2.0 * q["r"])))
    upper_angle = -np.array([-a_theta, a_theta, 120.0 - a_theta, 120.0 + a_theta,
                             240.0 - a_theta, 240.0 + a_theta])
    r_mat = np.zeros((6, 3))
    r_mat[:, 0] = q["r"] * _cosd(upper_angle)
    r_mat[:, 1] = -q["r"] * _sind(upper_angle)
    r_mat[:, 2] = 0.0

    b_theta = np.rad2deg(np.arcsin(q["D"] / (2.0 * q["R"])))
    base_angle = -np.array([b_theta - 60.0, 60.0 - b_theta, 60.0 + b_theta,
                            180.0 - b_theta, 180.0 + b_theta, 300.0 - b_theta])
    base_pos = np.zeros((6, 3))
    base_pos[:, 0] = q["R"] * _cosd(base_angle)
    base_pos[:, 1] = -q["R"] * _sind(base_angle)
    base_pos[:, 2] = q["Center_H"] - q["Base_H"]

    return {
        "r_Mat": r_mat,
        "Base_pos": base_pos,
        "z_off": q["UpperJ_Radis"],
        "cx": q["Cen_X"],
        "cy": q["Cen_Y"],
    }


def forward_lengths(P, g):
    """[N,6] 位姿 -> [N,6] 杆长（calresLengthBatch.m 的向量化等价实现）。"""
    P = np.atleast_2d(np.asarray(P, dtype=np.float64))
    N = P.shape[0]

    # 上平台铰点：Center_pos = [X+cx, Y+cy, Z+z_off]（:40-48）
    Cx = P[:, 3:4] + g["cx"]
    Cy = P[:, 4:5] + g["cy"]
    Cz = P[:, 5:6] + g["z_off"]

    S = np.empty((N, 6, 3))
    S[:, :, 0] = Cx + g["r_Mat"][None, :, 0]
    S[:, :, 1] = Cy + g["r_Mat"][None, :, 1]
    S[:, :, 2] = Cz + g["r_Mat"][None, :, 2]

    # R = Rx*Ry*Rz（:51-57）
    c1, s1 = _cosd(P[:, 0]), _sind(P[:, 0])
    c2, s2 = _cosd(P[:, 1]), _sind(P[:, 1])
    c3, s3 = _cosd(P[:, 2]), _sind(P[:, 2])

    R = np.empty((N, 3, 3))
    R[:, 0, 0] = c2 * c3
    R[:, 0, 1] = c2 * s3
    R[:, 0, 2] = s2
    R[:, 1, 0] = s1 * s2 * c3 - c1 * s3
    R[:, 1, 1] = c1 * c3 + s1 * s2 * s3
    R[:, 1, 2] = -s1 * c2
    R[:, 2, 0] = -c1 * s2 * c3 - s1 * s3
    R[:, 2, 1] = s1 * c3 - c1 * s2 * s3
    R[:, 2, 2] = c1 * c2

    # 旋转上平台铰点（:61-63）: Srot[n,pt,out] = sum_in R[n,out,in]*S[n,pt,in]
    Srot = np.einsum("noi,npi->npo", R, S)

    # 杆向量与杆长（:66-68）
    Bar = Srot - g["Base_pos"][None, :, :]
    return np.sqrt(np.sum(Bar ** 2, axis=2))


def sample_poses(n, seed=0, opt_bound=None):
    """在 opt_bound 盒内均匀采样位姿。"""
    rng = np.random.default_rng(seed)
    b = OPT_BOUND if opt_bound is None else np.asarray(opt_bound)
    lo, hi = b[1], b[0]
    return rng.uniform(lo, hi, size=(n, 6))


# 会被扰动的结构参数。Lower2bt 与 H_iron 只以和形式进入几何（完全等价），
# 故固定 H_iron 不动、只扰动 Lower2bt，避免把不可辨识方向混进数据。
PERTURB_KEYS = ["R", "r", "D", "d", "Upper2gd", "Upper_Radis",
                "Lower2bt", "Upper2ht", "Cen_X", "Cen_Y"]


def make_machine(rng, scale=0.01, base=None):
    """生成一个虚拟机构（各参数乘 1±scale）。Cen_X/Cen_Y 名义为 0，用绝对量 ±1mm。"""
    p = dict(PRESET_V2 if base is None else base)
    for k in PERTURB_KEYS:
        v = p[k]
        if abs(v) < 1e-9:
            p[k] = float(rng.uniform(-1.0, 1.0))
        else:
            p[k] = v * (1.0 + rng.uniform(-scale, scale))
    return p


def sample_valid_poses(g, n, rng, chunk=400000, max_round=40):
    """在 opt_bound 盒内采样，只保留六杆长都落在 [779,860] 的位姿。"""
    lo, hi = IPT_BOUND[1], IPT_BOUND[0]
    plo, phi = OPT_BOUND[1], OPT_BOUND[0]
    parts, got = [], 0
    for _ in range(max_round):
        P = rng.uniform(plo, phi, size=(chunk, 6))
        L = forward_lengths(P, g)
        ok = np.all((L >= lo) & (L <= hi), axis=1)
        if ok.any():
            parts.append(P[ok])
            got += int(ok.sum())
        if got >= n:
            break
    if not parts:
        raise RuntimeError("采样失败：没有任何位姿满足杆长区间")
    return np.vstack(parts)[:n]


if __name__ == "__main__":
    g0 = build_geometry(PRESET_V2)
    print("r_Mat[0] =", g0["r_Mat"][0])
    print("Base_pos[0] =", g0["Base_pos"][0])
    print("z_off =", g0["z_off"], " cx,cy =", g0["cx"], g0["cy"])
    L0 = forward_lengths(np.zeros((1, 6)), g0)
    print("零位姿六杆长 =", L0[0], " (文档记录 818.70)")
