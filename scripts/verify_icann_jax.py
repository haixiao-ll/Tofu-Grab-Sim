# -*- coding: utf-8 -*-
"""用论文原始 JAX 代码复现 prediction_data（参考实现）。

这个脚本故意不重写模型：它直接 import `model_training/build_network.py` 里的
`iCANNve_feature_explicit_solid`，加载 pkl 权重，逐步 forward，再乘回
`PK2_norm`。它是 NumPy 重实现的“真值”。

用法：
  python scripts/verify_icann_jax.py --model silken \
    --file data/extracted/prediction_data/individual_model/tofu_silken/train/rate40/conf-compr_silken_train_40pc_1.txt
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = (ROOT / "data/extracted/model_training").resolve()

# 经验标定：prediction_data = 原始 JAX 输出 × PK2_norm。
# 注意 execute_model_jit_all.py 里 PK2_norm_val 的顺序/注释不完全可靠；
# 这里以逐点复现为准：silken 5.9191、firm 67.9279、extrafirm 67.9279（约 5.7% 偏高）。
PK2_NORM = {"silken": 5.9191, "firm": 67.9279, "extrafirm": 67.9279}
RUN = {"silken": "silken_2", "firm": "firm_3", "extrafirm": "extrafirm_2"}


def _load_original():
    """把论文代码目录加入 sys.path 并 import 原始类。"""
    sys.path.insert(0, str(MODEL_ROOT))
    os.chdir(MODEL_ROOT)
    import jax
    from build_network import iCANNve_feature_explicit_solid
    from helpers import data_per_t

    return jax, iCANNve_feature_explicit_solid, data_per_t


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=list(PK2_NORM), default="silken")
    p.add_argument("--file", required=True, help="prediction_data 路径（20 列）")
    p.add_argument("--run", default=None, help="权重 run，默认用 RUN[model]")
    p.add_argument("--steps", type=int, default=149)
    args = p.parse_args()

    jax, model_cls, data_per_t = _load_original()
    run = args.run or RUN[args.model]
    pkl = MODEL_ROOT / f"results/individual_model/tofu_{args.model}/weights/{run}.pkl"
    with pkl.open("rb") as f:
        params = pickle.load(f)

    pred_file = Path(args.file)
    if not pred_file.is_absolute():
        pred_file = (ROOT / pred_file).resolve()
    ref = np.loadtxt(pred_file)[:, 14:20]
    load = np.loadtxt(MODEL_ROOT / "loadings" / pred_file.parent.relative_to(
        ROOT / "data/extracted/prediction_data/individual_model"
    ) / pred_file.name)
    n = min(args.steps, len(ref), len(load))

    model = model_cls([jax.random.PRNGKey(i) for i in range(4)])
    model.set_params(params)
    out = np.zeros((n, 6))
    for i in range(n):
        d = data_per_t()
        d.set_values(load[i])
        out[i] = np.asarray(model.forward(d))

    pred = out * PK2_NORM[args.model]
    err = pred[1:n] - ref[1:n]
    rmse = float(np.sqrt(np.mean(err**2)))
    raw = out[1:n].reshape(-1)
    target = ref[1:n].reshape(-1)
    scale = float(np.dot(raw, target) / max(np.dot(raw, raw), 1e-12))
    rmse_opt = float(np.sqrt(np.mean((raw * scale - target) ** 2)))
    print(f"model={args.model} run={run} steps={n}")
    print(f"RMSE={rmse:.6f}  ref_RMS={np.sqrt(np.mean(ref[1:n]**2)):.6f}")
    print(f"optimal_scale={scale:.4f}  RMSE_at_optimal={rmse_opt:.6f}")
    for i in [1, n // 2, n - 1]:
        print(f"  i={i:4d} ref={ref[i]} pred={pred[i]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
