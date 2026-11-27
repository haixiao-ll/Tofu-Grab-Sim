# -*- coding: utf-8 -*-
"""用 prediction_data 校验 iCANN NumPy 前向。

用法：
  python scripts/verify_icann.py --model silken --file data/extracted/prediction_data/individual_model/tofu_silken/train/rate40/conf-compr_silken_train_40pc_1.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tofu_sim.material.icann import ICANNModel, ICANNState, nye2ten  # noqa: E402

MODEL_RUN = {"silken": "silken_2", "firm": "firm_3", "extrafirm": "extrafirm_2"}
WATER = {"silken": 0.92, "firm": 0.87, "extrafirm": 0.86}
# 训练应力归一化因子（execute_model_jit_all.py；顺序 silken/firm/extrafirm）
PK2_NORM = {"silken": 5.9191, "firm": 67.9279, "extrafirm": 67.9279}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(MODEL_RUN), default="silken")
    p.add_argument("--file", required=True)
    args = p.parse_args()

    wpath = (
        ROOT
        / "data/extracted/model_training/results/individual_model"
        / f"tofu_{args.model}/weights/{MODEL_RUN[args.model]}.pkl"
    )
    model = ICANNModel(wpath, WATER[args.model], pk2_norm=PK2_NORM[args.model])
    data = np.loadtxt(args.file, delimiter=" ")
    # 第一列是 dt（每步增量），不是累计时间
    dt_col = data[:, 0]
    ref = data[:, 14:20]
    pred = np.zeros_like(ref)
    state = ICANNState()
    for i in range(len(data)):
        C = nye2ten(data[i, 1:7], 2.0)
        if i == 0:
            state = ICANNState(C_prev=C, Uv=np.eye(3))
            continue
        dt = float(dt_col[i])
        if dt <= 0:
            dt = float(np.median(dt_col[1:]))
        pred[i], state = model.step(C, dt, state)

    err = pred[1:] - ref[1:]
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = float(np.sqrt(np.mean(ref[1:] ** 2)))
    print(f"model={args.model} file={Path(args.file).name} n={len(data)}")
    print(f"RMSE={rmse:.6f}  ref_RMS={denom:.6f}  rel={rmse / max(denom, 1e-12):.3%}")
    for i in [0, 1, 2, len(data) // 2, len(data) - 1]:
        print(f"  i={i:4d} ref={ref[i]} pred={pred[i]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
