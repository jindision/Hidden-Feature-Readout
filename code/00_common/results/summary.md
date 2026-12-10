# 对比实验汇总

协议：10 台扰动机构 × 5000 位姿（几何参数 ±1%，Cen ±1 mm），杆长无噪声，seed 20261115。指标口径同 `04_算法/core/metrics.py`。

两张考卷：**失配** = 10 台扰动机构上的误差；**名义拟合** = 各学习方法在它所训练的名义结构上留出的题外位姿（`protocol.fit_set`）上的 err_index。耗时为实测（`runtime.json`），推理指批量求解一台机器的 5000 个位姿；训练耗时按单个种子计。

| 方法 | e_theta (°) | e_t (mm) | err_index | P95 | 名义拟合 err_index | 训练 | 推理 | 备注 |
|---|---|---|---|---|---|---|---|---|
| 名义网络 G（Ours 的基础网络） | — | — | — | — | — | — | — | missing |
| Geometric-FK（Yang 2022） | — | — | — | — | — | — | — | missing |
| KELM（Ma 2023） | — | — | — | — | — | — | — | missing |
| GraphConvTransformer（Zhu 2024） | — | — | — | — | — | — | — | missing |
| DQNN-ARMA（Tao 2025） | — | — | — | — | — | — | — | missing |
| RNSA-EC（Hu 2025） | — | — | — | — | — | — | — | missing |
| CDE-OpL（Xiang 2026） | — | — | — | — | — | — | — | missing |
| Ours（残差适配） | — | — | — | — | — | — | — | missing |
| Ours（几何标定） | — | — | — | — | — | — | — | missing |

## 各算法子文件夹

| 文件夹 | 方法 | 来源 |
|---|---|---|
| `01_Martyushev2025_elim` | 消元模板法 | Martyushev 2025 (MMT) |
| `02_Tao2025_dqnn_arma` | DQNN-ARMA | Tao, Zhou & Fan 2025 (Actuators) |
| `03_Hu2025_rnsa_ec` | RNSA-EC | Hu et al. 2025 (IEEE Access) |
| `04_Xiang2026_cde_opl` | CDE-OpL | Xiang et al. 2026 (CNLNSN) |
| `05_GraphConv2024` | GraphConvTransformer | Zhu et al. 2024 (SCIS) |
| `06_GeometricFK2022` | Geometric-FK | Yang et al. 2022 (Sensors) |
| `07_ours` | Ours | 实现在 Uncertainty_Robustness/04_算法 |
| `08_KELM2023` | KELM | Ma et al. 2023 (CAAI) |
