#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""solve.py — 转台几何不确定性补偿方案 · 唯一入口。

方案：
    名义网络（models/nominal_weights_v2.txt，零改动） -> q0 = net(L)
    残差补偿网（12->32->32->6，公差预训练初始化） -> q = q0 + F([L, q0])
    单机适配（20 个成对参考，默认 last_hidden 策略优化最后隐层和输出层） -> 适配后的 F

现场三步（配置全在下方 ★ 配置区，三个主函数可直接运行）：
    python -I solve.py --train            训练：生成虚拟机构数据 -> models/residual_v2.npz
    python -I solve.py --test [文件]      测试：每行 6 杆长 -> 每行 12 列（6 杆长 + 6 姿态）
    python -I solve.py --eval             评估：姿态 -> 扰动杆长 -> 解算 -> 与真值比误差（闭环）

辅助命令：
    python -I solve.py --selftest         基线自校验
    python -I solve.py --adapt ref.txt --ref-lengths refL.txt   用成对实测参考做单机适配
    python -I solve.py --calib            几何标定 + 物理解算评估
    python -I solve.py --noise            参考噪声扫描
    python -I solve.py --strategies       适配策略对比
    python -I solve.py --info             打印当前配置与模型状态

坐标约定（与交付包一致）：
    输入 L : [N,6] 六杆长，mm，单位与交付包 input.txt 相同
    输出 q : [N,6] 位姿 [RX RY RZ X Y Z]，deg,deg,deg,mm,mm,mm
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from core import geometry as G  # noqa: E402
from core import metrics as M  # noqa: E402
from core import net as N  # noqa: E402
from modules import pretrain as PT  # noqa: E402
from modules import adapt as AD  # noqa: E402
from modules.residual import SIZES as RES_SIZES, ResidualNet  # noqa: E402

MODEL_DIR = BASE / "models"

# =====================================================================
# ★★★★★★★★★★★★★★★★  现场配置区  ★★★★★★★★★★★★★★★★
#                                                                    #
#  现场只改这里。三个主函数（main_train / main_test / main_eval）      #
#  都读这块；改完在对应函数里按运行，或命令行 --train/--test/--eval。  #
#                                                                    #
# =====================================================================

# ---------- 通用 ----------
SEED = 20261115                       # 随机种子：训练集、测试机构、适配选点全部由它决定
MODEL_PATH = MODEL_DIR / "residual_v2.npz"   # 补偿网模型（训练写它，测试/评估读它）

# ---------- 训练 main_train ----------
TRAIN_N_MACHINES = 20                 # 虚拟机构台数（每台一组 ±公差的几何参数）
TRAIN_POSES_PER_MACHINE = 600         # 每台采样位姿数；总样本 = 台数 × 每台位姿数
TRAIN_TOL_SCALE = 0.01                # 几何参数相对扰动幅度（0.01 = ±1%，与真实公差同量级）
TRAIN_EPOCHS = 300                    # 最大训练轮数（有早停，通常跑不满）
TRAIN_BATCH = 512                     # 批大小
TRAIN_LR = 2e-3                       # 学习率（Adam）
TRAIN_PATIENCE = 40                   # 早停耐心：验证损失连续多少轮不降就停

# ---------- 测试 main_test ----------
TEST_INPUT = "input.txt"              # 默认输入文件：每行 6 个杆长(mm)，# 开头为注释
TEST_USE_MODEL = True                 # True 用"名义网络+补偿网"；False 只用名义网络（对照）
TEST_OUTPUT = ""                      # 输出文件；留空 = <输入名>_result.txt（与输入同目录）

# ---------- 评估 main_eval ----------
EVAL_N_MACHINES = 10                  # 评估机构台数（每台一组扰动参数）
EVAL_N_POSES = 5000                   # 每台评估位姿数
EVAL_REF_POOL = 800                   # 每台参考位姿池大小（从中抽 EVAL_N_REF 个做适配）
EVAL_N_REF = 20                       # 每台用于适配的参考点数
EVAL_LAM = 0.03                       # 适配岭回归系数 λ
EVAL_STRATEGY = "last_hidden"         # 适配策略：last_hidden / output_only / weighted_ls / low_rank
EVAL_NOISE_MM = 0.0                   # 杆长测量噪声 σ(mm)；0 = 无噪声（与公布数值逐位一致）

# =====================================================================
# ★★★★★★★★★★★★★★★  配置区结束  ★★★★★★★★★★★★★★★
# =====================================================================

REF_POOL = EVAL_REF_POOL             # 以下四个名字供辅助脚本与适配默认值使用
DEFAULT_N_REF = EVAL_N_REF
DEFAULT_LAM = EVAL_LAM
N_TEST_MACH = EVAL_N_MACHINES


# =====================================================================
# 方案封装（加载交付包网络 + 可选补偿）
# =====================================================================
class UncertaintySolver:
    """交付包网络 + 残差补偿 + 单机适配。"""

    def __init__(self, weights=None, residual=None,
                 nominal_params=None, adapted=False):
        self.W = weights if weights is not None else load_delivery_weights()
        self.residual = residual
        self.params = dict(nominal_params or G.PRESET_V2)
        self.adapted = adapted

    # ---- 推理 ----
    def predict(self, L, return_base=False):
        L = np.atleast_2d(np.asarray(L, dtype=float))
        q0 = N.forward(L, self.W)
        if self.residual is None:
            out = q0
        else:
            out = q0 + self.residual.predict_delta(L, q0)
        return (out, q0) if return_base else out

    # ---- 适配 ----
    def adapt(self, ref_poses, lam=DEFAULT_LAM, strategy=AD.DEFAULT_STRATEGY, ref_lengths=None):
        """ref_poses: [n,6] 该台机器的真实位姿（v2 格式）。

        参考位姿由外部测量设备给出，必须覆盖部署区域、与测试位姿分离。
        """
        if self.residual is None:
            raise RuntimeError("没有补偿网，无法适配。请先 --train 或加载模型。")
        ref = np.atleast_2d(np.asarray(ref_poses, dtype=float))
        geo = G.build_geometry(self.params)
        AD.adapt(self.residual, geo, ref, W=self.W, lam=lam, strategy=strategy, ref_lengths=ref_lengths)
        self.strategy = strategy
        self.adapted = True
        return self

    # ---- 存取 ----
    def save(self, path=MODEL_PATH):
        path = Path(path)
        if self.residual is None:
            raise RuntimeError("没有补偿网可保存")
        meta = {"adapted": self.adapted, "params": self.params,
                "sizes": RES_SIZES, "seed": SEED, "strategy": getattr(self, "strategy", "output_only")}
        self.residual.save(path, meta=meta)
        return path

    @classmethod
    def load(cls, path=MODEL_PATH, weights=None):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"缺少补偿网模型 {path}，请先运行 --train")
        meta_path = path.with_suffix(".json")
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        obj = cls(weights=weights, residual=ResidualNet.load(path),
                  nominal_params=meta.get("params"), adapted=meta.get("adapted", False))
        obj.strategy = meta.get("strategy", "output_only")
        return obj


# =====================================================================
# 数据与工具
# =====================================================================
_W_CACHE = None


def load_delivery_weights():
    """加载名义网络权重：随包 models/nominal_weights_v2.txt（与交付包逐字节一致的副本）。"""
    global _W_CACHE
    if _W_CACHE is None:
        _W_CACHE = N.load_weights_txt(N.find_weights(BASE))
    return _W_CACHE


def nominal_geo():
    return G.PRESET_V2


def build_test_machines(n_pose=EVAL_N_POSES, seed=SEED, n_mach=EVAL_N_MACHINES,
                        ref_pool=EVAL_REF_POOL, scale=TRAIN_TOL_SCALE):
    """评估用扰动机构：每台一组 ±scale 的几何参数 + n_pose 个测试位姿 + ref_pool 个参考位姿。"""
    out = []
    for j in range(n_mach):
        mp = G.make_machine(np.random.default_rng(seed + 700 + 20 + j), scale)
        gj = G.build_geometry(mp)
        P = G.sample_valid_poses(gj, n_pose, np.random.default_rng(seed + 5000 + j))
        pool = G.sample_valid_poses(gj, ref_pool, np.random.default_rng(seed + 9000 + j))
        out.append({"geo": gj, "params": mp, "P": P,
                    "L": G.forward_lengths(P, gj), "pool": pool})
    return out


# =====================================================================
# 子命令
# =====================================================================
def cmd_selftest():
    fails = []
    g = G.build_geometry(nominal_geo())
    L0 = G.forward_lengths(np.zeros((1, 6)), g)[0]
    print(f"[1] 零位姿六杆长 {np.array2string(L0, precision=3)}  均值 {L0.mean():.4f}")
    if abs(L0.mean() - 818.70) > 0.01:
        fails.append("零位姿杆长不等于 818.70")

    W = load_delivery_weights()
    gp = N.find_golden(BASE)
    if gp is None:
        print("[2] golden 向量：未随包提供，跳过（可选校验）")
    else:
        legs, pose_ref = N.parse_golden_h(gp)
        d = np.abs(N.forward(legs, W) - pose_ref).max()
        print(f"[2] golden {legs.shape[0]} 组前向最大误差 {d:.3e}  （来源 {gp.name}）")
        if d > 1e-4:
            fails.append(f"golden 误差 {d:.3e}")

    fake = np.array([[0.01, 0.02, 0.03, 0.1, 0.2, 0.3]])
    if not (np.allclose(M.e_theta(fake, 0), np.sqrt(.0014)) and
            np.allclose(M.e_t(fake, 0), np.sqrt(.14)) and
            np.allclose(M.err_index(fake, 0), np.sqrt(.0028))):
        fails.append("metrics numeric check failed")
    print(f"[3] 指标口径 e_theta/e_t/err_index 数值校验完成")
    print("\n" + "=" * 52)
    if fails:
        print("自校验失败：")
        for f in fails:
            print("  - " + f)
        return 1
    print("自校验通过")
    return 0


# =====================================================================
# 主函数 1/3  训练  —— 读配置区「训练」块
# =====================================================================
def main_train():
    """公差预训练：虚拟机构数据 -> 残差补偿网 -> 覆盖 MODEL_PATH。"""
    cfg = dict(n_machines=TRAIN_N_MACHINES, poses_per_machine=TRAIN_POSES_PER_MACHINE,
               tol_scale=TRAIN_TOL_SCALE, epochs=TRAIN_EPOCHS, batch=TRAIN_BATCH,
               lr=TRAIN_LR, patience=TRAIN_PATIENCE, seed=SEED)
    print("【训练】残差补偿网（公差预训练）")
    print(f"  配置：{TRAIN_N_MACHINES} 机构 × {TRAIN_POSES_PER_MACHINE} 位姿，"
          f"参数 ±{TRAIN_TOL_SCALE*100:.0f}%，epochs={TRAIN_EPOCHS} batch={TRAIN_BATCH} "
          f"lr={TRAIN_LR} patience={TRAIN_PATIENCE} seed={SEED}")
    L, q0, dY, _ = PT.build_pretrain_set(
        n_machines=TRAIN_N_MACHINES, poses_per_machine=TRAIN_POSES_PER_MACHINE,
        scale=TRAIN_TOL_SCALE, seed=SEED)
    print(f"  训练集 {len(L)} 样本")
    net = ResidualNet(seed=SEED)
    hist = net.fit(L, q0, dY, epochs=TRAIN_EPOCHS, batch=TRAIN_BATCH, lr=TRAIN_LR,
                   seed=SEED, patience=TRAIN_PATIENCE)
    print(f"  最优 epoch {hist['best_epoch']}，验证 MSE {hist['best_val_mse']:.6f}，"
          f"实跑 {hist['epochs_run']} 轮")
    solver = UncertaintySolver(residual=net, nominal_params=nominal_geo())
    if MODEL_PATH.exists():
        print(f"  ⚠ 将覆盖现有模型 {MODEL_PATH.name}")
    solver.save()
    meta = json.loads(MODEL_PATH.with_suffix(".json").read_text(encoding="utf-8"))
    meta["train_config"] = dict(cfg, best_epoch=hist["best_epoch"],
                                best_val_mse=hist["best_val_mse"],
                                epochs_run=hist["epochs_run"])
    MODEL_PATH.with_suffix(".json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  模型已保存: {MODEL_PATH}")
    return 0


# 在此运行：把下面的 False 改成 True，再把光标放进本函数按运行（F5），只跑训练
if False:
    sys.exit(main_train())


# =====================================================================
# 主函数 2/3  测试  —— 读配置区「测试」块
# =====================================================================
def main_test(path=None):
    """批量推理：每行 6 杆长 -> 每行 12 列（6 杆长 + 6 姿态）。path 省略时用 TEST_INPUT。"""
    data = Path(path) if path else Path(TEST_INPUT)
    if not data.is_absolute():
        data = BASE / data
    # 输入首行可能是 UTF-8 中文注释：显式 utf-8 + # 注释跳过
    L = np.loadtxt(data, ndmin=2, comments="#", encoding="utf-8")
    if L.shape[1] != 6:
        raise ValueError(f"输入需每行 6 个杆长，实际 {L.shape[1]} 列")
    if TEST_USE_MODEL:
        solver = UncertaintySolver.load(MODEL_PATH)
        tag = "名义网络 + 补偿网"
    else:
        solver = UncertaintySolver()
        tag = "仅名义网络（对照）"
    q = solver.predict(L)
    out = Path(TEST_OUTPUT) if TEST_OUTPUT else data.with_name(data.stem + "_result.txt")
    if not out.is_absolute():
        out = BASE / out
    out.parent.mkdir(parents=True, exist_ok=True)
    # 每行 12 列：前 6 列 = 输入杆长（原样），后 6 列 = 解算位姿
    np.savetxt(out, np.hstack([L, q]), fmt="%.6f",
               header="L1 L2 L3 L4 L5 L6 (mm)   RX RY RZ (deg)   X Y Z (mm)", comments="# ")
    print(f"【测试】{tag}")
    print(f"  输入 {L.shape[0]} 行杆长 <- {data}")
    print(f"  输出 {L.shape[0]} 行 × 12 列（6 杆长 + 6 姿态）-> {out}")
    print(f"  前 3 行:\n{np.hstack([L, q])[:3]}")
    return 0


# 在此运行：把下面的 False 改成 True，再把光标放进本函数按运行（F5），只跑测试
if False:
    sys.exit(main_test())


# =====================================================================
# 主函数 3/3  评估  —— 读配置区「评估」块
# =====================================================================
def main_eval(n_pose=None, strategy=None):
    """闭环评估：姿态 -> 扰动杆长 -> 解算 -> 与真值比误差。"""
    n_pose = EVAL_N_POSES if n_pose is None else n_pose
    strategy = EVAL_STRATEGY if strategy is None else strategy
    solver = UncertaintySolver.load(MODEL_PATH)
    base = UncertaintySolver()
    machines = build_test_machines(n_pose, n_mach=EVAL_N_MACHINES)
    et0 = []; ep0 = []; ei0 = []
    et1 = []; ep1 = []; ei1 = []
    for i, m in enumerate(machines):
        L = m["L"]
        if EVAL_NOISE_MM > 0:
            L = L + np.random.default_rng(SEED + 50000 + i).normal(0, EVAL_NOISE_MM, L.shape)
        q0 = base.predict(L)
        idx = np.random.default_rng(SEED + 30000 + i).choice(
            EVAL_REF_POOL, EVAL_N_REF, replace=False)
        s = UncertaintySolver(weights=base.W, residual=solver.residual.clone(),
                              nominal_params=m["params"])
        s.adapt(m["pool"][idx], lam=EVAL_LAM, strategy=strategy)
        q1 = s.predict(L)
        et0.append(M.e_theta(m["P"], q0)); ep0.append(M.e_t(m["P"], q0)); ei0.append(M.err_index(m["P"], q0))
        et1.append(M.e_theta(m["P"], q1)); ep1.append(M.e_t(m["P"], q1)); ei1.append(M.err_index(m["P"], q1))

    et0, ep0, ei0 = map(np.concatenate, (et0, ep0, ei0))
    et1, ep1, ei1 = map(np.concatenate, (et1, ep1, ei1))
    r = {
        "baseline": {"e_theta": float(et0.mean()), "e_t": float(ep0.mean()),
                     "err_index": float(ei0.mean()), "err_index_p95": float(np.percentile(ei0, 95))},
        "solution": {"e_theta": float(et1.mean()), "e_t": float(ep1.mean()),
                     "err_index": float(ei1.mean()), "err_index_p95": float(np.percentile(ei1, 95))},
    }
    r["improvement"] = {
        "e_theta_pct": (1 - r["solution"]["e_theta"] / r["baseline"]["e_theta"]) * 100,
        "e_t_pct": (1 - r["solution"]["e_t"] / r["baseline"]["e_t"]) * 100,
        "err_index_pct": (1 - r["solution"]["err_index"] / r["baseline"]["err_index"]) * 100,
    }
    r["adaptation_strategy"] = strategy
    r["config"] = {"n_machines": EVAL_N_MACHINES, "n_poses": n_pose, "n_ref": EVAL_N_REF,
                   "lam": EVAL_LAM, "noise_mm": EVAL_NOISE_MM, "seed": SEED}
    print(f"【评估】闭环：姿态 -> 扰动杆长 -> 解算 -> 比真值")
    print(f"  配置：{EVAL_N_MACHINES} 机构 × {n_pose} 位姿，参考 {EVAL_N_REF} 点，"
          f"λ={EVAL_LAM}，噪声 σ={EVAL_NOISE_MM} mm，strategy={strategy}")
    print(f"  {'':<12}{'e_theta(°)':>12}{'e_t(mm)':>12}{'err_index':>12}{'P95':>10}")
    for k, label in (("baseline", "基线 B0"), ("solution", "最终方案")):
        v = r[k]
        print(f"  {label:<12}{v['e_theta']:>12.6f}{v['e_t']:>12.6f}{v['err_index']:>12.6f}{v['err_index_p95']:>10.4f}")
    print(f"  {'改善':<12}{r['improvement']['e_theta_pct']:>11.1f}%"
          f"{r['improvement']['e_t_pct']:>11.1f}%{r['improvement']['err_index_pct']:>11.1f}%")
    out = BASE / "docs" / "eval_result.json"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(r, f, ensure_ascii=False, indent=2)
    print(f"\n  结果已写入 {out}")
    return 0


# 在此运行：把下面的 False 改成 True，再把光标放进本函数按运行（F5），只跑评估
if False:
    sys.exit(main_eval())


# ---- 在此运行：把光标放进 main_eval 按 F5，只跑评估 ----
# if __name__ == "__main__":
#     sys.exit(main_eval())


def cmd_adapt(path, lam=DEFAULT_LAM, strategy=AD.DEFAULT_STRATEGY, ref_lengths_path=None, model_path=MODEL_PATH):
    ref = np.loadtxt(Path(path), ndmin=2, comments="#", encoding="utf-8")
    if ref.shape[1] != 6:
        raise ValueError(f"参考位姿需每行 6 列，实际 {ref.shape[1]}")
    if ref_lengths_path is None:
        raise ValueError("Real adaptation requires --ref-lengths with paired measured lengths. Legacy synthetic geometry adaptation is available through the Python API.")
    lengths = np.loadtxt(Path(ref_lengths_path), ndmin=2, comments="#", encoding="utf-8")
    solver = UncertaintySolver.load(model_path)
    solver.adapt(ref, lam=lam, strategy=strategy, ref_lengths=lengths)
    adapted_path = Path(model_path).with_name(Path(model_path).stem + "_adapted.npz")
    p = solver.save(adapted_path)
    print(f"已用 {len(ref)} 个参考位姿适配，保存至 {p}")
    return 0


def cmd_info():
    print(f"名义网络权重: {N.find_weights(BASE)}")
    print(f"默认适配策略: {EVAL_STRATEGY}，可选策略: {AD.STRATEGIES}")
    W = load_delivery_weights()
    print(f"  网络 {W['n_in']}->{'->'.join(str(s[1]) for s in W['shape'])}，{W['nlayers']} 层")
    print(f"补偿网模型: {MODEL_PATH}")
    if MODEL_PATH.exists():
        s = UncertaintySolver.load()
        print(f"  结构 {RES_SIZES}，归一化已载入")
    else:
        print("  [未训练] 运行 --train")
    print(f"几何参数: {nominal_geo()}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--train", action="store_true", help="训练：读配置区「训练」块")
    ap.add_argument("--eval", action="store_true", help="评估：读配置区「评估」块")
    ap.add_argument("--test", nargs="?", const=TEST_INPUT, default=None, metavar="FILE",
                    help="测试：每行 6 杆长 -> 每行 12 列；省略 FILE 用配置区 TEST_INPUT")
    ap.add_argument("--adapt", metavar="REF_FILE")
    ap.add_argument("--info", action="store_true")
    ap.add_argument("--calib", action="store_true", help="calibration-solver evaluation (geometry calibration + physical solve)")
    ap.add_argument("--noise", action="store_true", help="full reference-noise sweep")
    ap.add_argument("--strategies", action="store_true", help="four adaptation-strategy comparison")
    ap.add_argument("--strategy", choices=AD.STRATEGIES, default=None,
                    help="覆盖配置区 EVAL_STRATEGY")
    ap.add_argument("--ref-lengths", help="paired measured reference lengths, N x 6 plain text")
    ap.add_argument("--model", default=None, help="覆盖配置区 MODEL_PATH（适配用）")
    ap.add_argument("--np", type=int, default=None, help="覆盖配置区 EVAL_N_POSES")
    ap.add_argument("--lam", type=float, default=None, help="覆盖配置区 EVAL_LAM")
    a = ap.parse_args()

    if a.calib:
        from modules.calibration_solver import main as run_calib
        return run_calib()
    if a.noise:
        from eval_noise import main as run_noise
        return run_noise()
    if a.strategies:
        from eval_adapt_strategies import main as run_strategies
        return run_strategies()
    if a.selftest:
        return cmd_selftest()
    if a.train:
        return main_train()
    if a.eval:
        return main_eval(a.np, a.strategy)
    if a.test is not None:
        return main_test(a.test)
    if a.adapt:
        return cmd_adapt(a.adapt, DEFAULT_LAM if a.lam is None else a.lam,
                         strategy=AD.DEFAULT_STRATEGY if a.strategy is None else a.strategy,
                         ref_lengths_path=a.ref_lengths,
                         model_path=MODEL_PATH if a.model is None else Path(a.model))
    if a.info:
        return cmd_info()
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
