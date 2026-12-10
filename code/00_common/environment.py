#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""environment.py — 记录对比实验所在的软硬件环境（论文"实验环境"表的数据来源）。

只在当前机器上查询，不安装任何东西。MATLAB 版本无法从 Python 查到，取自 5-2/训练/README.md 的记录。
运行（在 对比实验/ 下）：python 00_common/environment.py  → results/environment.json
"""
import json
import platform
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy
import scipy
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = Path(__file__).resolve().parent          # 00_common/；上一级是 对比实验/
OUT = HERE.parents[0] / "results" / "environment.json"


def powershell(cmd):
    """跑一条 PowerShell 查询，返回去空白后的文本（强制 UTF-8，避免中文系统名乱码）。"""
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; " + cmd],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return (r.stdout or "").strip()


def main():
    caption = powershell("(Get-CimInstance Win32_OperatingSystem).Caption")
    m = re.search(r"Windows-(\d+)-([\d.]+)", platform.platform())
    windows = f"Windows {m.group(1)} ({m.group(2)})" if m else caption
    gpu_name = gpu_mem = gpu_driver = None
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                        "--format=csv,noheader"], capture_output=True, text=True, errors="replace")
    if r.returncode == 0 and r.stdout.strip():
        gpu_name, gpu_mem, gpu_driver = [s.strip() for s in r.stdout.strip().splitlines()[0].split(",")]
    env = {
        "os": windows,
        "os_caption": caption,
        "cpu": powershell("(Get-CimInstance Win32_Processor).Name"),
        "cores": int(powershell("(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum")),
        "threads": int(powershell(
            "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfLogicalProcessors -Sum).Sum")),
        "ram_gb": float(powershell("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)")),
        "gpu": {"name": gpu_name, "memory_mib": int(gpu_mem.split()[0]) if gpu_mem else None, "driver": gpu_driver},
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "matplotlib": matplotlib.__version__,
        "matlab": "R2023b",
        "matlab_source": "5-2/训练/README.md",
        "device_use": {"nominal_network_training": "MATLAB, GPU",
                       "everything_else": "Python, CPU"},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(env, ensure_ascii=False, indent=2))
    print("->", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
