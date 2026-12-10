# JCAM code and result archive

Code and archived results for the manuscript

> **Closed-form readout of hidden features for per-platform pose compensation with a frozen forward-kinematics network**

Hongjin Zhang, Kun Chen, Qun Xu — 2026-12-09 version.

This folder is self-contained for the supported commands below. It can be moved
or copied anywhere; all paths are resolved relative to `main.py`.

## Quick start

```bash
python -m pip install -r requirements.txt
python main.py --verify
```

`--verify` re-checks the archived numbers without retraining or refitting:
it reads the result JSON and the per-pose arrays and prints `PASS` when the main
table, the ablation table and the per-pose means all agree.

Other commands:

```bash
python main.py --summary       # print the main and ablation tables
python main.py --eval          # re-run the main comparison (a few minutes)
python main.py --ablation      # re-run the ablation table
python main.py --all           # eval + ablation + verify
python main.py --demo          # run the nominal geometry and network once
python main.py --demo-readout  # fit the closed-form readout on a synthetic platform
python main.py --full          # note on what is not re-trained (the 6-h nominal network)
```

## Directory

```
JCAM_code_release/
├── README.md
├── requirements.txt
├── main.py                 unified entry point
├── verify_results.py       JSON + per-pose verification
└── code/
    ├── core/               geometry, frame conversion, metrics, network helpers
    │   ├── geometry.py     pose -> six leg lengths (inverse kinematics)
    │   ├── frame.py        core frame <-> user frame
    │   ├── metrics.py      e_theta, e_t, err_index
    │   ├── net.py          nominal-network weight parser and forward pass
    │   └── mlp.py
    ├── models/
    │   ├── nominal_weights_v2.txt   trained nominal network (6-32-64-64-32-6)
    │   ├── residual_v2.npz/.json    pretrained residual head (reference pipeline)
    │   └── golden_v2.h
    ├── solve.py              machine generation, solver, weight loading
    ├── eval_noise.py         reference-noise helper
    ├── modules/              adapt / pretrain / residual / calibration
    ├── 21_user_frame/
    │   ├── run.py          main comparison
    │   ├── ablation.py     ablation
    │   └── results/
    │       ├── main_user.json       main table
    │       ├── ablation_user.json   ablation table
    │       └── perpose/*.npz        per-pose P_true / P_pred, 50,000 each
    └── 00_common/
        ├── direct_pipeline.py       hidden-feature readout implementation
        ├── compensation.py          shared helpers for the comparison
        ├── protocol.py              shared evaluation protocol
        └── ...                      other comparison helpers
```

## What the verification checks

`verify_results.py` checks three layers:

1. **Main table.** `code/21_user_frame/results/main_user.json` must contain the
   paper values (4 decimal places):

   | method | composite error | e_theta (deg) | e_t (mm) |
   |---|---:|---:|---:|
   | nominal network `G`, no compensation | 0.4800 | 0.0912 | 4.6219 |
   | hidden-feature readout (ours) | 0.0205 | 0.0136 | 0.1413 |
   | affine pose-error correction | 0.0229 | 0.0149 | 0.1566 |
   | support-vector residual regression | 0.0424 | 0.0351 | 0.2065 |
   | transfer fine-tuning, all layers | 0.0519 | 0.0311 | 0.3785 |
   | transfer fine-tuning, output layer | 0.0748 | 0.0472 | 0.4958 |
   | deviation network | 0.0269 | 0.0181 | 0.1804 |

2. **Ablation table.** `ablation_user.json` must contain
   `full = 0.0205`, `no_products = 0.0229`, `no_block = 0.0226`,
   `no_hidden = 0.0229`, `no_output = 0.0251`, `fixed_lambda = 0.0216`.
   The paper's last ablation row (“readout replaced by the gradient-trained
   deviation network”, 0.0269) is the main-table `dev` method; it is not the
   extra `gradient` key in `ablation_user.json`.

3. **Per-pose arrays.** For each method in `perpose/*.npz`, the script loads
   `P_true` and `P_pred` (50,000 x 6, user frame) and recomputes
   `e_theta`, `e_t`, `err_index` with `code/core/metrics.py`; the means must
   match the JSON values to 1e-9. All methods must share the same `P_true`.

A successful run ends with:

```
PASS: 主表、消融表、逐位姿均值全部与归档一致。
```

## Self-contained readout demo

`python main.py --demo-readout` runs the closed-form readout on a synthetic
±1% platform: 20 reference pairs, 200 test poses. It prints the nominal-network
error and the corrected error, e.g. `0.66 -> 0.02`; no external solver modules
are needed. This demonstrates the `gmerge2` path in `direct_pipeline.py` with
the bundled weights.

## Provenance

- All numbers are the **user-frame refit** (`21_user_frame`), not the older
  core-frame development runs.
- Ten perturbed platforms, 5,000 test poses each (50,000 total), 20 paired
  reference measurements per platform, structural tolerance ±1%.
- `main_user.json` and `ablation_user.json` are the files used to build the
  manuscript tables; `perpose/*.npz` contain the per-pose ground truth and
  predictions used for the per-platform figure.

## Re-running the tables

`python main.py --eval` re-runs the main comparison: it regenerates the ten
perturbed platforms and reference pairs, refits the proposed readout and the
affine/SVR baselines, and writes `results/main_user.json` plus the per-pose
arrays. `python main.py --ablation` re-runs every ablation row and writes
`ablation_user.json`. `python main.py --all` runs both and then verifies them.

The nominal network weights are bundled; the 6-hour nominal-network training is
not repeated. The three core-trained baselines (`tl_all`, `tl_last`, `dev`) are
read from the archived user-frame per-pose predictions, because their original
core-frame training runs are not part of this release. The `gradient` key in
`ablation_user.json` is an extra archived run; the paper's last ablation row
uses the main-table `dev` value.

All other numbers in the main table and the ablation table are recomputed from
the geometry, the nominal weights and the reference pairs.

## Requirements

`requirements.txt` lists the Python packages used by the archive:

- `numpy` — required by the verifier, geometry and network forward pass;
- `scipy` and `scikit-learn` — used by the comparison and ablation runs.

Python 3.10+ is recommended (the archive was produced with Python 3.12).

## License

No license file is included. Copyright remains with the authors; add an
explicit license before public redistribution if one is intended.