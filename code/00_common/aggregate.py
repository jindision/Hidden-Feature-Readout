#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""aggregate.py — 扫各子文件夹 results/，汇总成 对比实验/results/summary.json + summary.md。

只读各算法自己写的 JSON，不重算。两张考卷（失配 / 名义拟合）和实测耗时并排列出。
运行（在 对比实验/ 下）：python 00_common/aggregate.py
"""
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

C = Path(__file__).resolve().parents[1]          # 00_common/ 的上一级是 对比实验/
OUT = C / "results"
OUT.mkdir(exist_ok=True)

# (子文件夹, 结果文件名, 显示名, 是否本方法, runtime.json 里的键, 备注)
ORDER = [
    ("07_ours",              "nominal_net.json",      "名义网络 G（Ours 的基础网络）",   False, "nominal_net",
     "6-32-64-64-32-6，无补偿"),
    ("06_GeometricFK2022",   "geometric_fk.json",     "Geometric-FK（Yang 2022）",       False, "geometric_fk",
     "被动铰链 LM，名义几何"),
    ("08_KELM2023",          "kelm.json",             "KELM（Ma 2023）",                 False, "kelm",
     "RBF 核岭回归，闭式拟合"),
    ("05_GraphConv2024",     "graphconv.json",        "GraphConvTransformer（Zhu 2024）", False, "graphconv",
     "共用训练配方，3 个种子"),
    ("02_Tao2025_dqnn_arma", "dqn_arma.json",         "DQNN-ARMA（Tao 2025）",           False, "dqn_arma",
     "共用训练配方，3 个种子"),
    ("03_Hu2025_rnsa_ec",    "rnsa.json",             "RNSA-EC（Hu 2025）",              False, "rnsa",
     "共用训练配方，3 个种子"),
    ("04_Xiang2026_cde_opl", "cde_opl.json",          "CDE-OpL（Xiang 2026）",           False, "cde_opl",
     "聚类 → 蒸馏 → 名义几何 LM 精化"),
    ("07_ours",              "ours_nn.json",          "Ours（残差适配）",                 True,  "ours_residual",
     "残差网 + 20 组参考测量适配（last_hidden）"),
    ("07_ours",              "ours_calibration.json", "Ours（几何标定）",                 True,  "ours_calibration",
     "8 参数标定 + Newton 解算，20 组参考测量"),
]
FOLDERS = [
    ("01_Martyushev2025_elim", "消元模板法", "Martyushev 2025 (MMT)"),
    ("02_Tao2025_dqnn_arma", "DQNN-ARMA", "Tao, Zhou & Fan 2025 (Actuators)"),
    ("03_Hu2025_rnsa_ec", "RNSA-EC", "Hu et al. 2025 (IEEE Access)"),
    ("04_Xiang2026_cde_opl", "CDE-OpL", "Xiang et al. 2026 (CNLNSN)"),
    ("05_GraphConv2024", "GraphConvTransformer", "Zhu et al. 2024 (SCIS)"),
    ("06_GeometricFK2022", "Geometric-FK", "Yang et al. 2022 (Sensors)"),
    ("07_ours", "Ours", "实现在 Uncertainty_Robustness/04_算法"),
    ("08_KELM2023", "KELM", "Ma et al. 2023 (CAAI)"),
]


def fmt(v, nd=4):
    if v is None:
        return "—"
    return f"{v:.2e}" if abs(v) < 1e-6 else f"{v:.{nd}f}"


def dur(seconds):
    if seconds is None:
        return "—"
    if seconds < 90:
        return f"{seconds:.1f} s"
    if seconds < 5400:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def main():
    rt_path = OUT / "runtime.json"
    rt = json.loads(rt_path.read_text(encoding="utf-8"))["methods"] if rt_path.exists() else {}
    rows = []
    for sub, fn, label, ours, rk, note in ORDER:
        p = C / sub / "results" / fn
        if not p.exists():
            rows.append({"folder": sub, "file": fn, "label": label, "ours": ours, "status": "missing"})
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("status") == "not_applicable" or "pooled" not in d:
            rows.append({"folder": sub, "file": fn, "label": label, "ours": ours, "status": "not_applicable"})
            continue
        fit = d.get("nominal_fit")
        t = rt.get(rk, {})
        rows.append({"folder": sub, "file": fn, "label": label, "ours": ours, "status": "ok",
                     "source": d.get("source", ""), "note": note,
                     "fit_err_index": fit["err_index_mean"] if fit else None,
                     "training": dur(t.get("training_seconds")) if t else None,
                     "inference_ms": t.get("inference_ms") if t else None,
                     **d["pooled"]})

    mp = C / "01_Martyushev2025_elim" / "results" / "martyushev.json"
    if mp.exists():
        m = json.loads(mp.read_text(encoding="utf-8"))
        rows.insert(1, {"folder": "01_Martyushev2025_elim", "file": "martyushev.json", "label": "消元模板法（Martyushev 2025）",
                        "ours": False, "status": m["status"], "gate_mm": m.get("gate_mm")})

    (OUT / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 对比实验汇总", "",
          "协议：10 台扰动机构 × 5000 位姿（几何参数 ±1%，Cen ±1 mm），杆长无噪声，seed 20261115。"
          "指标口径同 `04_算法/core/metrics.py`。", "",
          "两张考卷：**失配** = 10 台扰动机构上的误差；**名义拟合** = 各学习方法在它所训练的名义结构上"
          "留出的题外位姿（`protocol.fit_set`）上的 err_index。耗时为实测（`runtime.json`），"
          "推理指批量求解一台机器的 5000 个位姿；训练耗时按单个种子计。", "",
          "| 方法 | e_theta (°) | e_t (mm) | err_index | P95 | 名义拟合 err_index | 训练 | 推理 | 备注 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] != "ok":
            tag = "未在残差容差内返回解" if r["status"] == "not_applicable" else r["status"]
            md.append(f"| {r['label']} | — | — | — | — | — | — | — | {tag} |")
        else:
            inf = "—" if r["inference_ms"] is None else (f"{r['inference_ms']:.2f}" if r["inference_ms"] < 100
                                                       else f"{r['inference_ms']:,.0f}") + " ms"
            md.append(f"| {r['label']} | {fmt(r['e_theta_mean'])} | {fmt(r['e_t_mean'], 3)} | "
                      f"**{fmt(r['err_index_mean'])}** | {fmt(r['err_index_p95'])} | {fmt(r['fit_err_index'])} | "
                      f"{r['training'] or '—'} | {inf} | {r['note']} |")
    md += ["", "## 各算法子文件夹", "", "| 文件夹 | 方法 | 来源 |", "|---|---|---|"]
    md += [f"| `{folder}` | {name} | {src} |" for folder, name, src in FOLDERS]
    (OUT / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
