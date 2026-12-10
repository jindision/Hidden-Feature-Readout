#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""main.py — JCAM 代码归档的统一入口。

支持的命令（都在本目录下运行）：
    python main.py --verify     复核主表、消融表与逐位姿归档（推荐）
    python main.py --summary    打印主表与消融表
    python main.py --demo       用随包权重跑一次核心几何/网络前向
    python main.py --full       说明完整重训/对比所需的原始模块（本归档不含）
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "00_common"))

RES = CODE / "21_user_frame" / "results"


def cmd_verify():
    import verify_results
    return verify_results.main()


def cmd_summary():
    main = json.loads((RES / "main_user.json").read_text(encoding="utf-8"))
    abl = json.loads((RES / "ablation_user.json").read_text(encoding="utf-8"))
    print("主表（main_user.json）")
    print(f"{'method':<14}{'err_index':>12}{'e_theta':>12}{'e_t':>12}")
    for key, m in main["methods"].items():
        print(f"{key:<14}{m['err']:>12.6f}{m['e_theta']:>12.6f}{m['e_t']:>12.6f}")
    print("\n消融（ablation_user.json）")
    for key, v in abl.items():
        print(f"{key:<14}{v:>12.6f}")
    print("\n注：论文消融表最后一行“读出替换为梯度训练的偏差网络”对应主表 dev，"
          "不是 ablation_user.json 的额外键 gradient。")
    return 0


def cmd_demo():
    import numpy as np
    from core import geometry as G
    from core import net as N

    geo = G.build_geometry(G.PRESET_V2)
    L0 = G.forward_lengths(np.zeros((1, 6)), geo)
    weights = N.load_weights_txt(CODE / "models" / "nominal_weights_v2.txt")
    pose = N.forward(L0, weights)
    print("零位姿六杆长 (mm):", np.round(L0[0], 2).tolist())
    print("名义网络 G(L0):", np.round(pose[0], 4).tolist())
    print("期望零位杆长约 818.70 mm；位姿约 [0, 0, 0, 0, 0, 0]。")
    return 0


def cmd_demo_readout():
    import numpy as np
    from core import geometry as G
    from core import frame as F
    from core import metrics as M
    import compensation as C
    import direct_pipeline as DP

    rng = np.random.default_rng(2026)
    g_nom = G.build_geometry(G.PRESET_V2)
    g_bad = G.build_geometry(G.make_machine(rng, scale=0.01, base=G.PRESET_V2))
    ref = G.sample_valid_poses(g_nom, 20, rng)
    test = G.sample_valid_poses(g_nom, 200, rng)
    inp = {
        "ref_poses": ref,
        "ref_lengths": G.forward_lengths(ref, g_bad),
        "L_test": G.forward_lengths(test, g_bad),
        "P_true": test,
    }
    cfg = dict(DP.DEFAULT_CFG)
    cfg.update(head="gmerge2", cv_lambda=True, penalize_intercept=False,
               steps=0, frame="user")
    pose, fit_s, pred_s, pick = DP.fit_predict(inp, cfg, head=DP.gmerge2_head())
    Ptrue = F.to_user(test)
    g_user = F.to_user(C.g_predict(inp["L_test"]))
    e_g = float(M.err_index(Ptrue, g_user).mean())
    e_o = float(M.err_index(Ptrue, pose).mean())
    print(f"synthetic platform: 200 test poses, 20 reference pairs")
    print(f"nominal network G: composite error {e_g:.6f}")
    print(f"gmerge2 readout : composite error {e_o:.6f}")
    print(f"fit {fit_s*1e3:.1f} ms, predict {pred_s*1e3:.2f} ms, "
          f"lambda={pick.get('lambda'):.3g}, lambda_hidden={pick.get('lambda_hidden'):.3g}")
    return 0


def _run_script(name):
    path = CODE / "21_user_frame" / name
    return subprocess.call([sys.executable, str(path)])


def cmd_eval():
    """Re-run the main comparison table."""
    return _run_script("run.py")


def cmd_ablation():
    """Re-run the ablation table."""
    return _run_script("ablation.py")


def cmd_all():
    rc = 0
    rc |= cmd_eval()
    rc |= cmd_ablation()
    rc |= cmd_verify()
    return rc


def cmd_full():
    print("The nominal network is bundled as models/nominal_weights_v2.txt; "
          "its 6-hour training is not re-run here.")
    print("The main comparison and ablation can be re-run with:")
    print("  python main.py --eval")
    print("  python main.py --ablation")
    return 0


def main():
    p = argparse.ArgumentParser(description="JCAM code archive entry point")
    p.add_argument("--verify", action="store_true", help="复核主表/消融/逐位姿归档")
    p.add_argument("--summary", action="store_true", help="打印主表与消融表")
    p.add_argument("--eval", action="store_true", help="重跑主对比表（约几分钟）")
    p.add_argument("--ablation", action="store_true", help="重跑消融表")
    p.add_argument("--all", action="store_true", help="重跑主表+消融并复核")
    p.add_argument("--demo", action="store_true", help="跑一次核心几何/网络前向")
    p.add_argument("--demo-readout", action="store_true", help="在合成平台上跑一次 gmerge2 读出")
    p.add_argument("--full", action="store_true", help="说明完整重训的范围")
    a = p.parse_args()
    if a.verify:
        return cmd_verify()
    if a.summary:
        return cmd_summary()
    if a.eval:
        return cmd_eval()
    if a.ablation:
        return cmd_ablation()
    if a.all:
        return cmd_all()
    if a.demo:
        return cmd_demo()
    if a.demo_readout:
        return cmd_demo_readout()
    if a.full:
        return cmd_full()
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())